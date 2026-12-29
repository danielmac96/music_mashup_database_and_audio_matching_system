"""Separation on the Mac's GPU (stems/demucs_mps.py; readme §5.3). The GPU
itself is not here: what is pinned is that the split convolutions equal the
whole ones, that no call torch would refuse is left in htdemucs, that a bad GPU
run is refused, and that the CPU takes over."""
import importlib

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402


class _OnGpu:
    """Lets a CPU tensor take the split path."""
    type = "mps"


@pytest.fixture()
def split(monkeypatch):
    from stems import demucs_mps as dm

    class T(torch.Tensor):
        @property
        def device(self):
            return _OnGpu()

    return dm, lambda x: x.as_subclass(T)


@pytest.mark.parametrize("k,s,p,d,g", [(8, 4, 2, 1, 1), (3, 1, 1, 1, 1),
                                       (3, 1, 2, 2, 1), (1, 1, 0, 1, 1),
                                       (3, 1, 1, 1, 2), (5, 3, 4, 2, 1)])
@pytest.mark.parametrize("length", [101, 256, 999, 1000])
def test_split_conv1d_equals_the_whole(split, monkeypatch, k, s, p, d, g, length):
    dm, gpu = split
    monkeypatch.setattr(dm, "LIMIT", 100)
    x, w, b = torch.randn(2, 4, length), torch.randn(6, 4 // g, k), torch.randn(6)
    got = dm.conv1d(gpu(x), w, b, (s,), (p,), (d,), g).as_subclass(torch.Tensor)
    assert torch.allclose(got, F.conv1d(x, w, b, s, p, d, g), atol=1e-5)


@pytest.mark.parametrize("k,s,p,op,g", [(8, 4, 0, 0, 1), (8, 4, 2, 1, 1),
                                        (3, 1, 1, 0, 2), (4, 2, 1, 0, 1)])
@pytest.mark.parametrize("length", [101, 250, 777])
def test_split_conv_transpose1d_equals_the_whole(split, monkeypatch, k, s, p, op, g, length):
    dm, gpu = split
    monkeypatch.setattr(dm, "LIMIT", 100)
    x, w, b = torch.randn(2, 4, length), torch.randn(4, 6 // g, k), torch.randn(6)
    got = dm.conv_transpose1d(gpu(x), w, b, (s,), (p,), (op,), g).as_subclass(torch.Tensor)
    assert torch.allclose(got, F.conv_transpose1d(x, w, b, s, p, op, g), atol=1e-5)


def test_htdemucs_makes_no_convolution_torch_refuses_on_the_gpu(split, monkeypatch):
    """A real htdemucs (random weights, one 7.8 s segment): over the limit as
    shipped, never over it once split, and the same output."""
    pytest.importorskip("demucs")
    from demucs.htdemucs import HTDemucs
    dm, gpu = split
    torch.manual_seed(0)
    model = HTDemucs(["drums", "bass", "other", "vocals"], samplerate=44100,
                     segment=7.8, bottom_channels=64, channels=8, t_layers=1).eval()
    sides = []

    def spy(real):
        def f(x, *a, **k):
            y = real(x, *a, **k)
            sides.append(max(*x.shape, *y.shape))
            return y
        return f

    real = {n: getattr(F, n) for n in ("conv1d", "conv_transpose1d", "conv2d",
                                       "conv_transpose2d")}
    for n, fn in real.items():
        monkeypatch.setattr(F, n, spy(fn))
    x = torch.randn(1, 2, 343980)
    with torch.no_grad():
        whole = model(x)
        assert max(sides) > dm.LIMIT
        sides.clear()
        monkeypatch.setattr(dm, "_conv1d", spy(real["conv1d"]))
        monkeypatch.setattr(dm, "_conv_transpose1d", spy(real["conv_transpose1d"]))
        for n in ("conv1d", "conv_transpose1d"):
            monkeypatch.setattr(F, n, lambda x, *a, _f=getattr(dm, n), **k:
                                _f(gpu(x), *a, **k).as_subclass(torch.Tensor))
        cut = model(x)
    assert sides and max(sides) <= dm.LIMIT
    assert torch.allclose(whole, cut, atol=1e-4)


def test_a_broken_gpu_result_is_refused():
    from stems.demucs_mps import check_sources
    src = torch.randn(4, 2, 1000)
    mix = src.sum(0)
    check_sources(mix, src)
    check_sources(mix, src * 0.9)
    with pytest.raises(RuntimeError, match="add up"):
        check_sources(mix, src * 0)
    bad = src.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="finite"):
        check_sources(mix, bad)
    check_sources(mix * float("nan"), bad)      # a silent file fails the same on the cpu


def _mac(monkeypatch, mac=True, seen=True):
    import config
    monkeypatch.delenv("MASHUP_ALLIN1_DEVICE", raising=False)
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "apple_silicon", lambda: mac)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: seen)
    return config


def test_the_gpu_is_the_default_on_apple_silicon_only(monkeypatch):
    from analysis import allin1_runner
    from stems import separate as sep
    config = _mac(monkeypatch)
    assert config.current_allin1_device() == sep.demucs_device() == "mps"
    assert allin1_runner._device("mps") == "cpu"        # no Metal kernels
    monkeypatch.setenv("MASHUP_ALLIN1_DEVICE", "cpu")
    assert sep.demucs_device() == "cpu"
    _mac(monkeypatch, seen=False)
    assert sep.demucs_device() == "cpu"
    _mac(monkeypatch, mac=False)
    assert config.current_allin1_device() == "cpu"
    monkeypatch.setenv("MASHUP_ALLIN1_DEVICE", "mps")
    assert config.current_allin1_device() == "cpu"


def test_a_gpu_separation_leaves_the_cores_to_the_analyses(monkeypatch):
    import config
    from stems import separate as sep
    monkeypatch.setattr(config, "DEMUCS_THREADS", 7)
    assert sep.demucs_threads("mps") == 2 and sep.thread_env("mps")["OMP_NUM_THREADS"] == "2"
    assert sep.demucs_threads("cpu") == sep.demucs_threads("cuda") == 7


@pytest.mark.parametrize("device,entry", [("mps", "demucs_mps.py"), ("cpu", "-m")])
def test_only_the_gpu_run_goes_through_the_wrapper(monkeypatch, tmp_path, device, entry):
    from api.workers import _progress
    from stems import separate as sep
    cmds = []
    monkeypatch.setattr(_progress, "stream_subprocess",
                        lambda cmd, *a, **k: cmds.append(cmd) or (_ for _ in ()).throw(
                            FileNotFoundError()))
    assert sep._run_demucs_four(tmp_path / "a.mp3", tmp_path, {}, device=device) is None
    assert cmds[0][1].endswith(entry)
    assert cmds[0][cmds[0].index("-d") + 1] == device


def test_a_failed_gpu_run_is_separated_on_the_cpu(tmp_path, monkeypatch):
    from tests.test_phase5_compute import _setup, _song
    config, models = _setup(tmp_path, monkeypatch)
    from analysis import threads
    from api.workers import stages
    importlib.reload(stages)
    import stems.separate as sep
    raw = tmp_path / "raw.mp3"
    raw.write_bytes(b"x")
    sid = _song(models, "s", status="downloaded")
    conn = models.get_conn()
    conn.execute("UPDATE songs SET raw_path=? WHERE id=?", (str(raw), sid))
    conn.commit()
    conn.close()
    runs = []

    def fake(**kw):
        runs.append((kw["device"], threads.BUDGET.snapshot()["held"]["demucs"]))
        return None if kw["device"] == "mps" else {"vocals": raw, "separator": "t"}

    monkeypatch.setattr(sep, "separate", fake)
    monkeypatch.setattr(sep, "demucs_device", lambda: "mps")
    stages.do_stems(sid)
    clamp = threads.BUDGET.clamp
    assert runs == [("mps", clamp(sep.demucs_threads("mps"))),
                    ("cpu", clamp(config.DEMUCS_THREADS))]
