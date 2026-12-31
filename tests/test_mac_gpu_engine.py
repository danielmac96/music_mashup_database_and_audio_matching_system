"""The Mac GPU engines kept loaded beside the app (mac_gpu/; readme §5.3, §5.5).
MLX is not here: what is pinned is the hand-over (a real child process running
the real loop with stand-in models), when the engine is used, and that the
app's own engines take over when it fails."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tests.test_allin1_stage import FakeResult, _song, env  # noqa: F401

ROOT = Path(__file__).parent.parent
SOURCES = ("drums", "bass", "other", "vocals")

# mac_gpu/child.py with its two models replaced; it prints as the libraries do.
FAKE_CHILD = """
import os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, soundfile as sf, child
def separate(req):
    print("a library talking on stdout")
    if "die" in req["audio"]: os._exit(3)
    if "bad" in req["audio"]: raise ValueError("no such song")
    os.makedirs(req["out"], exist_ok=True)
    for s in ("drums", "bass", "other", "vocals"):
        sf.write(os.path.join(req["out"], s + ".wav"), np.full((4410, 2), 0.1), 44100)
    return {"pid": os.getpid()}
def sections(req):
    assert set(req["stems"]) == {"drums", "bass", "other", "vocals"}
    n = 800
    np.savez(req["out"], beats=np.arange(0, 8, .5), downbeats=np.arange(0, 8, 2.),
             beat_positions=np.tile([1, 2, 3, 4], 4), embeddings=np.ones((4, n, 24, 1)),
             act_beat=np.ones(n), act_downbeat=np.ones(n), act_segment=np.ones(n),
             act_label=np.ones((10, n)))
    return {"bpm": 120.0, "segments": [[0.0, 8.0, "chorus"]], "pid": os.getpid()}
child.OPS = {"separate": separate, "sections": sections}
child.main()
"""


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    from mac_gpu import client
    script = tmp_path / "fake_child.py"
    script.write_text(FAKE_CHILD, encoding="utf-8")
    monkeypatch.setattr(client, "_command",
                        lambda: [sys.executable, str(script), str(ROOT / "mac_gpu")])
    monkeypatch.setattr(client, "available", lambda: True)
    yield client
    client.close()


def _stems(tmp_path):
    return {s: tmp_path / f"{s}.flac" for s in SOURCES}


def test_one_process_answers_both_and_stays_loaded(engine, tmp_path):
    engine.separate(tmp_path / "a.mp3", tmp_path / "out", 0.25)
    pid = engine._PROC.pid
    assert {p.stem for p in (tmp_path / "out").iterdir()} == set(SOURCES)
    from analysis.allin1_runner import summarise
    s = summarise(engine.sections(_stems(tmp_path), "harmonix-fold0"))
    assert engine._PROC.pid == pid
    assert s["bpm"] == 120.0 and s["downbeats"] == [0.0, 2.0, 4.0, 6.0]
    assert s["beat_positions"][:4] == [1, 2, 3, 4]
    assert s["segments"] == [[0.0, 8.0, "chorus"]]
    assert s["embedding"].shape == (4, 4, 24)


def test_a_failed_song_keeps_the_process_and_a_dead_one_is_replaced(engine, tmp_path):
    with pytest.raises(RuntimeError, match="no such song"):
        engine.separate(tmp_path / "bad.mp3", tmp_path / "x", 0.25)
    pid = engine._PROC.pid
    with pytest.raises(RuntimeError, match="no answer"):
        engine.separate(tmp_path / "die.mp3", tmp_path / "y", 0.25)
    engine.separate(tmp_path / "a.mp3", tmp_path / "z", 0.25)
    assert engine._PROC.pid != pid


def test_an_engine_that_cannot_start_falls_back_instead_of_failing(monkeypatch, tmp_path):
    """Starting the child can raise an OSError (not executable, a broken
    environment); the separation falls back on RuntimeError alone, so a raw
    OSError would fail the track instead of trying the next engine."""
    from mac_gpu import client
    from stems import separate as sep

    def refuse(*a, **k):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(client.subprocess, "Popen", refuse)
    monkeypatch.setattr(client, "_PROC", None)
    with pytest.raises(RuntimeError, match="did not start"):
        client.separate(tmp_path / "a.mp3", tmp_path / "out", 0.25)
    assert client._PROC is None
    out = {k: tmp_path / f"{k}.flac" for k in sep.STEM_KINDS}
    assert sep._run_demucs_four(tmp_path / "a.mp3", tmp_path / "w", out,
                                device="mlx") is None


def test_it_is_used_only_when_set_up_on_a_mac_with_the_gpu_on(tmp_path, monkeypatch):
    import config
    from mac_gpu import client
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    device = {"is": "mps"}
    monkeypatch.setattr(config, "current_allin1_device", lambda: device["is"])
    client.python().parent.mkdir(parents=True)
    client.python().write_text("", encoding="utf-8")
    assert not client.available()           # the setup stopped half way
    client.ready_file().write_text('{"all-in-one-mlx": "1.0.14"}', encoding="utf-8")
    assert client.available()
    from analysis import allin1_runner
    assert allin1_runner.engine_version() == "mlx-1.0.14"
    assert allin1_runner.missing() is None  # torch's allin1 is not needed
    device["is"] = "cpu"                    # the off switch
    assert not client.available()


def test_separation_tries_the_kept_engine_then_todays(monkeypatch):
    from mac_gpu import client
    from stems import separate as sep
    monkeypatch.setattr(sep, "demucs_device", lambda: "mps")
    monkeypatch.setattr(client, "available", lambda: False)
    assert sep.separation_devices() == ["mps", "cpu"]
    monkeypatch.setattr(client, "available", lambda: True)
    assert sep.separation_devices() == ["mlx", "mps", "cpu"]
    monkeypatch.setattr(sep, "demucs_device", lambda: "cpu")
    assert sep.separation_devices() == ["cpu"]


def test_its_stems_are_written_as_todays_are(engine, tmp_path):
    from stems import separate as sep
    out = {k: tmp_path / f"{k}.flac" for k in sep.STEM_KINDS}
    assert sep._run_demucs_four(tmp_path / "a.mp3", tmp_path / "w", out, device="mlx")
    bed, _ = sf.read(out["instrumental"])
    assert sf.info(str(out["vocals"])).subtype == "PCM_16"
    assert np.allclose(bed, 0.3, atol=1e-3)
    assert sep._run_demucs_four(tmp_path / "bad.mp3", tmp_path / "w2", out,
                                device="mlx") is None


def test_sections_without_stems_separate_first(engine, tmp_path):
    from analysis import allin1_runner
    timings = {}
    r = allin1_runner.run(tmp_path / "a.mp3", None, device="mps", timings=timings)
    assert r["bpm"] == 120.0 and {"demix", "inference"} <= set(timings)


def test_a_failed_gpu_section_run_is_retried_on_the_cpu(env, monkeypatch):
    models, stages, tmp, _ = env
    import config
    from analysis import allin1_runner as runner
    from analysis import threads
    monkeypatch.setattr(config, "current_allin1_device", lambda: "mps")
    monkeypatch.setattr(runner, "missing_torch", lambda: None)
    runs = []

    def run(full, stems, device="cpu", **k):
        runs.append(device)
        if device == "mps":
            raise RuntimeError("the Mac GPU engine stopped")
        return FakeResult()
    monkeypatch.setattr(runner, "run", run)
    song = _song(models, tmp)
    stages.do_allin1(song)
    assert runs == ["mps", "cpu"]
    assert models.get_song(song)["allin1_state"] == "done"
    assert threads.BUDGET.snapshot()["in_use"] == 0


def test_the_child_keeps_the_songs_level_and_refuses_broken_stems(tmp_path, monkeypatch):
    from mac_gpu import child
    t = np.arange(44100) / 44100
    song = np.stack([0.5 * np.sin(2 * np.pi * 220 * t), 0.3 * np.sin(2 * np.pi * 330 * t)])
    monkeypatch.setattr(child, "_decode", lambda p: song.astype(np.float32))
    share = {"drums": 0.1, "bass": 0.2, "other": 0.3, "vocals": 0.4}

    class Separator:
        def update_parameter(self, overlap): assert overlap == 0.1
        def separate_tensor(self, x):
            assert abs(float(x.mean(0).std()) - 1) < 1e-3     # Demucs' level step
            return x, {k: x * v for k, v in share.items()}
    monkeypatch.setitem(child._LOADED, "demucs", Separator())
    child.separate({"audio": "a", "out": str(tmp_path / "o"), "overlap": 0.1})
    got = sum(sf.read(str(tmp_path / "o" / f"{k}.wav"))[0] for k in share)
    assert np.allclose(got.T, song, atol=1e-3)
    share.update(vocals=0.0, other=0.0)
    with pytest.raises(RuntimeError, match="add up"):
        child.separate({"audio": "a", "out": str(tmp_path / "p"), "overlap": 0.1})
    with pytest.raises(RuntimeError, match="finite"):
        child.check_sources(song, np.full((4, 2, 44100), np.nan))


def test_one_fold_runs_as_an_ensemble_of_one(monkeypatch):
    """all-in-one-mlx 1.0.14 calls every model with return_embeddings, which a
    single fold does not take."""
    from mac_gpu import child

    class Ensemble:
        def __init__(self, models): self.models = models
        def parameters(self): return []

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m
    core = module("mlx.core", eval=lambda *_: None)
    module("mlx", core=core)
    module("allin1_mlx")
    module("allin1_mlx.models", load_pretrained_model_mlx=lambda n: n)
    module("allin1_mlx.models.ensemble_mlx", EnsembleMLX=Ensemble)
    monkeypatch.setattr(child, "_LOADED", {})
    assert child._allin1("harmonix-fold0").models == ["harmonix-fold0"]
