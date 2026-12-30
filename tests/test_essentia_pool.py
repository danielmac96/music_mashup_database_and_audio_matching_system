"""Essentia in its own processes (analysis/essentia_pool.py, readme §2): the
same numbers as on this thread, a dead child never fails a track, and the
children are let go."""
import sys
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis import essentia_groups, essentia_pool  # noqa: E402


@pytest.fixture
def pool(monkeypatch):
    essentia_pool.close()
    monkeypatch.setenv("MASHUP_ANALYSIS_PROCESSES", "1")
    yield essentia_pool
    essentia_pool.close()


def _wav(path, secs=6.0, hz=220.0):
    import soundfile as sf
    t = np.arange(int(44100 * secs)) / 44100
    y = 0.4 * np.sin(2 * np.pi * hz * t) * (0.3 + 0.7 * ((t % 0.5) < 0.1))
    sf.write(str(path), np.stack([y, y], 1), 44100)
    return path


class _Future:
    def __init__(self, exc):
        self.exc = exc

    def result(self):
        raise self.exc


class _DeadPool:
    closed = False

    def submit(self, *a):
        return _Future(BrokenProcessPool("a child was killed"))

    def shutdown(self, **kw):
        self.closed = True


def test_off_in_the_suite_and_on_by_default(monkeypatch):
    assert essentia_pool.enabled() is False          # tests/conftest.py
    monkeypatch.delenv("MASHUP_ANALYSIS_PROCESSES")
    import config
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    assert essentia_pool.enabled() is True
    monkeypatch.setattr(config, "_load_settings", lambda: {"analysis_processes": False})
    assert essentia_pool.enabled() is False


def test_a_child_never_opens_a_pool(monkeypatch, pool):
    monkeypatch.setattr(pool, "_IN_CHILD", True)
    assert pool.enabled() is False


def test_children_never_outnumber_the_cores(monkeypatch, pool):
    import config
    from analysis import threads
    for cores in (1, 2, 4, 8, 12, 32):
        for a, q in ((1, 1), (2, 2), (6, 4)):
            monkeypatch.setattr(threads, "cores", lambda c=cores: c)
            monkeypatch.setattr(config, "ANALYSIS_WORKERS", a)
            monkeypatch.setattr(config, "QUICK_WORKERS", q)
            assert 1 <= pool.size() <= cores
            # One song's stems use only the cores its worker holds.
            assert pool.stems_at_once() <= threads.worker_thread_cap()


@pytest.mark.real_analyzer_code
def test_a_dead_child_is_measured_here_and_the_pool_replaced(monkeypatch, pool, tmp_path):
    dead = _DeadPool()
    monkeypatch.setattr(pool, "_POOL", dead)
    monkeypatch.setattr(essentia_groups, "available", lambda: True)
    monkeypatch.setattr(essentia_groups, "_runners", lambda frames_out=None: {
        s: (lambda sig, s=s: {"step": s, "secs": sig.secs}) for s in essentia_groups.STEPS})
    out = essentia_groups.analyze_file_essentia(_wav(tmp_path / "a.wav", 1.0))
    assert out["rhythm"] == {"step": "rhythm", "secs": 1.0}
    assert dead.closed and pool._POOL is None and pool._BUSY == 0


def test_idle_children_are_let_go_but_never_a_busy_pool(monkeypatch, pool):
    p = _DeadPool()
    monkeypatch.setattr(pool, "_POOL", p)
    monkeypatch.setattr(pool, "_BUSY", 1)
    pool._close_if_idle()
    assert not p.closed
    monkeypatch.setattr(pool, "_BUSY", 0)
    pool._close_if_idle()
    assert p.closed and pool._POOL is None


def test_one_songs_stems_run_side_by_side_and_are_written_in_order(
        monkeypatch, pool, tmp_path):
    """The stems meet at a barrier only a concurrent run can pass, and each
    stem's row still takes the mix's tempo and key."""
    from api.workers import stages
    from database import models
    paths = {k: str(_wav(tmp_path / f"{k}.wav", 1.0, 200 + 50 * i))
             for i, k in enumerate(("full", "vocals", "instrumental", "bass"))}
    barrier = threading.Barrier(4, timeout=20)
    core = {"rhythm": {"bpm": 124.0}, "tonal": {"key": "A"}}

    def fake(song_id, stem_type, path, key, on_progress, extra=(), **kw):
        barrier.wait()
        return ({**core} if stem_type == "full" else {"loudness": {"of": stem_type}}), False

    rows = []
    monkeypatch.setattr(pool, "stems_at_once", lambda: 4)
    monkeypatch.setattr(stages, "_run_essentia", fake)
    monkeypatch.setattr("analysis.project.essentia_core_complete", lambda e: True)
    monkeypatch.setattr("analysis.project.core_from_essentia", lambda e: dict(e))
    monkeypatch.setattr("analysis.project.extras_from_essentia", lambda e, a: {})
    monkeypatch.setattr(models, "set_stem_content_hash", lambda *a: None)
    monkeypatch.setattr(models, "update_features_extras", lambda *a, **k: None)
    monkeypatch.setattr("database.alignment.live_pipeline", lambda *a, **k: "p")
    monkeypatch.setattr("analysis.timeseries.have", lambda *a, **k: True)
    monkeypatch.setattr(stages, "_record", lambda *a, **k: None)
    monkeypatch.setattr("analysis.quality.residual_vocal_ratio", lambda *a: None)
    monkeypatch.setattr(stages, "upsert_features",
                        lambda sid, stem, f: rows.append((stem, f)))
    done, failed = stages._analyze_stems(1, paths, stages._ANALYSIS_STEM_ORDER, None)
    assert done == ["full", "vocals", "instrumental", "bass"] and not failed
    assert [r[0] for r in rows] == ["full", "vocals", "instrumental"]
    assert all(r[1]["rhythm"] == core["rhythm"] and r[1]["tonal"] == core["tonal"]
               for r in rows)


@pytest.mark.real_essentia
def test_a_child_measures_exactly_what_this_thread_does(monkeypatch, pool, tmp_path):
    wav = _wav(tmp_path / "a.wav")
    there, here = {}, {}
    timings = {}
    a = essentia_groups.analyze_file_essentia(wav, frames_out=there, timings=timings)
    assert pool._POOL is not None, "the pool was not used"
    monkeypatch.setenv("MASHUP_ANALYSIS_PROCESSES", "0")
    b = essentia_groups.analyze_file_essentia(wav, frames_out=here)
    assert a == b and set(a) == set(essentia_groups.STEPS)
    assert there.keys() == here.keys()
    for k in here:
        assert np.array_equal(there[k], here[k])
    assert timings["load"] > 0 and timings["audio_secs"] == pytest.approx(6.0)
