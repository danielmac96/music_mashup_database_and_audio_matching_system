"""Bar lines stay on the exact beats they were cut on (readme §5.5, §7).

The cut from stored frames used to keep each beat's FRAME time: 46.44 ms wide,
where the timing gate judges bar lines to 25 ms. Most first-cut pairs failed on
it, and a section whose rounded start passed its own first bar line lost that
bar, so its pairs landed a bar late."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

N_FRAMES = 3000


def _track():
    from analysis import timeseries as ts
    rng = np.random.default_rng(3)

    def frames():
        chroma = rng.random((12, N_FRAMES)).astype(np.float32)
        return ts.StemFrames(
            step=ts.STEP_SECS, chroma=chroma / np.linalg.norm(chroma, axis=0),
            mfcc=(rng.random((13, N_FRAMES)) * 20 - 10).astype(np.float32),
            bands=(rng.random((8, N_FRAMES)) * 1e5).astype(np.float32),
            curves=(rng.random((len(ts.CURVE_ROWS), N_FRAMES)) * .3).astype(np.float32))
    return ts.TrackFrames(stems={k: frames() for k in
                                 ("full", "vocals", "instrumental", "bass")})


def _beats(bpm, start=0.137):
    from analysis import timeseries as ts
    n = int((N_FRAMES * ts.STEP_SECS - start) * bpm / 60.0) - 1
    return [start + i * 60.0 / bpm for i in range(n)]


def _cut(tmp, beats, bpm, segments=None):
    from analysis.structure import detect_sections
    grid = {"beat_times": beats, "bpm": bpm, "beat_phase": 0}
    if segments:
        grid["downbeats"] = beats[::4]
    return detect_sections(tmp / "a.wav", tmp / "v.wav", inst_path=tmp / "i.wav",
                           bass_path=tmp / "b.wav", grid=grid, frames=_track(),
                           fixed_segments=segments, timings={})


@pytest.mark.parametrize("bpm", [97.3, 124.0, 127.6])
@pytest.mark.parametrize("allin1", [False, True])
def test_a_cut_from_frames_keeps_the_exact_bar_lines(tmp_path, bpm, allin1):
    beats = _beats(bpm)
    segments = ([(beats[i], beats[i + 32], "chorus" if i % 64 else "verse")
                 for i in range(0, len(beats) - 32, 32)] if allin1 else None)
    out = _cut(tmp_path, beats, bpm, segments)
    assert len(out) > 1
    lines = np.asarray(beats[::4])
    for sec in out:
        for d in sec["downbeats"]:
            assert np.abs(lines - d).min() < 1e-3
        # Its first bar line is its start: no bar lost to rounding.
        if np.abs(lines - sec["start_sec"]).min() < 1e-3:
            assert sec["downbeats"][0] == pytest.approx(sec["start_sec"], abs=1e-3)


def test_two_first_cuts_on_perfect_grids_pass_the_timing_gate(tmp_path):
    from matcher.phrase_align import place
    a, b = _cut(tmp_path, _beats(124.0), 124.0), _cut(tmp_path, _beats(126.3, .31), 126.3)
    placed = [place(v, i, 124.0 / 126.3) for v in a for i in b
              if len(v["downbeats"]) >= 8 and len(i["downbeats"]) >= 8]
    assert placed
    assert np.mean([p["timing_ok"] == 1 for p in placed]) > 0.9


# ── Repairing a library cut before the fix ───────────────────────────────────

def _as_stored_before(sections, all_lines):
    """What the old cut wrote: frame times, edges to 10 ms, and no bar line
    before the rounded start."""
    from analysis.timeseries import STEP_SECS as S

    def q(t):
        return round(t / S) * S
    out = []
    for s in sections:
        lo, hi = q(s["start_sec"]), q(s["end_sec"])
        lines = ([t for t in all_lines if lo - 1e-3 <= t < hi] if all_lines is not None
                 else [round(q(t), 4) for t in s["downbeats"]])
        out.append({**s, "start_sec": round(lo, 2), "end_sec": round(hi, 2),
                    "beat_times": [round(q(t), 4) for t in s["beat_times"]],
                    "downbeats": lines, "bar_count": float(len(lines))})
    return out


def _sections(beats, bars=8):
    n = bars * 4
    return [{"start_sec": round(beats[i], 4), "end_sec": round(beats[i + n], 4),
             "label": "chorus", "energy": .7, "vocal_presence": .9,
             "beat_times": [round(t, 4) for t in beats[i:i + n + 1]],
             "downbeats": [round(t, 4) for t in beats[i:i + n:4]],
             "bar_count": float(bars), "chroma": [.1] * 12, "bpm_source": "section",
             "engine_label": "chorus", "downbeat_conf": .8}
            for i in range(0, len(beats) - n, n)]


@pytest.mark.parametrize("allin1", [False, True])
def test_the_repair_restores_what_the_old_cut_rounded(allin1):
    from analysis.structure import exact_bar_lines
    beats = _beats(127.6)
    good = _sections(beats)
    lines = beats[::4] if allin1 else None
    old = _as_stored_before(good, lines)
    if allin1:
        assert any(o["downbeats"][0] > g["downbeats"][0] + 1 for o, g in zip(old, good))
    fixed = exact_bar_lines(old, beats, lines)
    for f, g in zip(fixed, good):
        assert f["start_sec"] == pytest.approx(g["start_sec"], abs=1e-3)
        assert np.allclose(f["downbeats"], g["downbeats"], atol=1e-3)
        assert f["bar_count"] == g["bar_count"]
        assert {k: f[k] for k in ("label", "energy", "chroma")} == \
            {k: g[k] for k in ("label", "energy", "chroma")}
    assert exact_bar_lines(fixed, beats, lines) is None      # nothing left to move
    assert exact_bar_lines(old, [], lines) is None           # no beats: left alone


def test_a_section_far_from_any_beat_is_left_where_it_is():
    from analysis.structure import exact_bar_lines
    beats = [float(i) for i in range(40)]
    sec = {"start_sec": 4.4, "end_sec": 12.01, "downbeats": [4.4, 8.02], "beat_times": []}
    out = exact_bar_lines([sec], beats)[0]
    assert out["start_sec"] == 4.4 and out["end_sec"] == 12.0
    assert out["downbeats"] == [4.4, 8.0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "mashup.db"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path / "settings"))
    import config
    import database.models as models
    for mod in (config, models):
        importlib.reload(mod)
    models.init_db()
    return models


def test_repairing_a_library_keeps_every_rating_on_its_section(env):
    from database import alignment
    m = env
    beats = _beats(127.6)
    good = _sections(beats)
    song, bed = (m.upsert_song(title=t, artist="A", source_url=f"http://x/{t}",
                               duration_secs=130.0, status="analysed") for t in "vb")
    alignment.store_allin1(song, alignment.PIPELINE, {
        "bpm": 128, "beats": beats, "downbeats": beats[::4], "segments": [],
        "beat_positions": [1, 2, 3, 4]})
    alignment.replace_allin1_sections(song, alignment.PIPELINE,
                                      _as_stored_before(good, beats[::4]))
    m.upsert_features(bed, "full", {"bpm": 127.6, "beat_times": beats})
    m.replace_sections(bed, _as_stored_before(good, None))
    m.upsert_pair_feedback(song, bed, "love", vocal_section=1002, inst_section=1, rating=5)
    conn = m.get_conn()
    before = [tuple(r) for r in conn.execute("SELECT * FROM pair_feedback")]
    conn.close()

    assert alignment.repair_bar_lines() == 2
    for sid in (song, bed):
        for s, g in zip(m.get_sections(sid), good):
            assert np.allclose(s["downbeats"], g["downbeats"], atol=1e-3)
            assert s["label"] == "chorus" and s["energy"] == .7
    assert m.get_sections(song)[2]["section_index"] == 1002
    assert m.get_sections(song)[2]["downbeat_conf"] == .8
    conn = m.get_conn()
    after = [tuple(r) for r in conn.execute("SELECT * FROM pair_feedback")]
    conn.close()
    assert after == before
    assert alignment.repair_bar_lines() == 0                 # once per library


def test_score_library_repairs_before_it_scores():
    src = (ROOT / "api" / "workers" / "match_worker.py").read_text(encoding="utf-8")
    assert src.index("repair_bar_lines()") < src.index("score_all_pairs(bpm_max_diff")
