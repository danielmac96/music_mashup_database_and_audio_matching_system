"""Phase 6 of the UX plan: what you export sounds like what you auditioned,
at a predictable level, and opens where you finish the track.

The 2026-10-15 simulation: mixdowns were peak-normalised only when they
clipped (no loudness target, true peaks at 0 dBFS); server renders used the
phase vocoder while Studio played SoundTouch.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
SRC = ROOT / "frontend" / "src"
SR = 44100


def _beats(secs=60, amp=1.4):
    y = np.zeros(SR * secs, dtype="float64")
    hit = np.exp(-np.arange(4000) / 600) * np.sin(2 * np.pi * 55 * np.arange(4000) / SR)
    for k in range(0, len(y) - 4000, SR // 2):
        y[k:k + 4000] += amp * hit
    return y + 0.05 * np.random.default_rng(1).standard_normal(len(y))


# ── loudness and true peak ────────────────────────────────────────────────────

def test_the_meter_reads_the_bs1770_reference():
    from render.master import integrated_lufs
    t = np.arange(SR * 10) / SR
    # A 997 Hz sine at −20 dBFS, mono: −23.0 LUFS (BS.1770's own check).
    assert integrated_lufs(0.1 * np.sin(2 * np.pi * 997 * t), SR) == pytest.approx(-23.0, abs=0.1)
    assert integrated_lufs(np.zeros(SR * 2), SR) is None


@pytest.mark.parametrize("target", [-16.0, -14.0, -11.0])
def test_master_hits_the_target_and_never_passes_the_ceiling(target):
    from render.master import master, true_peak_db
    out, rep = master(_beats(), SR, target_lufs=target)
    assert rep["lufs"] == pytest.approx(target, abs=1.0)
    assert rep["true_peak"] <= -1.0 + 0.05
    assert true_peak_db(out) <= -1.0 + 0.05


def test_without_a_target_only_the_ceiling_applies():
    from render.master import master
    quiet = 0.01 * _beats()
    out, rep = master(quiet, SR)
    assert rep["gain_db"] == 0.0
    assert np.allclose(out, quiet.astype("float32"), atol=1e-6), "a quiet mix is never boosted"
    loud, rep = master(_beats(amp=3.0), SR)
    assert rep["true_peak"] <= -0.95


def test_every_mixdown_is_mastered():
    src = (ROOT / "render" / "mixdown.py").read_text(encoding="utf-8")
    assert "from render.master import master" in src
    assert "master(mix, MIXDOWN_SR, target_lufs=loudness_target)" in src
    assert "peak_normalise(mix)" not in src
    studio = (ROOT / "api" / "routes" / "studio.py").read_text(encoding="utf-8")
    assert "loudness_target: Optional[float]" in studio
    assert "api.startMixdown(clips, MIXDOWN_LUFS)" in (SRC / "components" / "MixStudio.jsx").read_text(encoding="utf-8")


# ── Rubber Band ───────────────────────────────────────────────────────────────

def test_rubber_band_is_used_when_ffmpeg_has_it(monkeypatch):
    from render import dsp
    monkeypatch.setenv("MASHUP_STRETCH", "auto")
    if not dsp._rubberband_available():
        pytest.skip("this ffmpeg has no rubberband filter")
    y = (0.5 * np.sin(2 * np.pi * 220 * np.arange(SR * 4) / SR)).astype("float32")
    out = dsp.conform(y, SR, 1.05, -2)
    assert len(y) / len(out) == pytest.approx(1.05, rel=0.01)
    f = np.abs(np.fft.rfft(out[: SR * 2]))
    assert np.argmax(f) * SR / (SR * 2) == pytest.approx(220 * 2 ** (-2 / 12), abs=1.0)


def test_a_rubber_band_failure_falls_back_to_the_vocoder(monkeypatch):
    from render import dsp
    monkeypatch.setenv("MASHUP_STRETCH", "auto")
    monkeypatch.setattr(dsp, "_rubberband_available", lambda: True)

    def boom(*a, **k):
        raise RuntimeError("no filter")
    monkeypatch.setattr(dsp, "_rubberband", boom)
    y = (0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)).astype("float32")
    out = dsp.conform(y, SR, 1.1, 0)
    assert len(out) == pytest.approx(len(y) / 1.1, rel=0.02)


def test_the_suite_pins_the_vocoder_and_the_engine_can_be_forced(monkeypatch):
    from render import dsp
    assert dsp.stretch_engine() == "librosa"       # conftest: MASHUP_STRETCH=librosa
    monkeypatch.setenv("MASHUP_STRETCH", "rubberband")
    monkeypatch.setattr(dsp, "_rubberband_available", lambda: False)
    assert dsp.stretch_engine() == "librosa", "asked for but missing: the vocoder"


# ── hear the export ───────────────────────────────────────────────────────────

def test_the_csv_times_each_pair_back_to_back():
    from render.exports import PLAY_BARS, pairs_csv
    rows = [{"vocal_artist": "V", "vocal_title": f"v{n}", "inst_artist": "B",
             "inst_title": f"b{n}", "vocal_bpm": 120.0, "vocal_camelot": "8A",
             "vocal_section_start": 10.0, "vocal_section_end": 40.0} for n in range(3)]
    assert PLAY_BARS * 240.0 / 120.0 == 64.0      # 64 s a pair
    csv_text = pairs_csv(rows)
    assert csv_text.splitlines()[0].endswith(",start,note")
    assert ",2:08," in csv_text.splitlines()[3]


def test_studio_can_play_the_rendered_wav_and_shows_its_level():
    ms = (SRC / "components" / "MixStudio.jsx").read_text(encoding="utf-8")
    assert "const toggleHear = () =>" in ms and "new Audio(api.mixdownAudioUrl(exportToken))" in ms
    assert "engineRef.current?.stop();" in ms[ms.index("const toggleHear"):ms.index("const toggleHear") + 600]
    assert "exportMeas.lufs.toFixed(1)} LUFS" in ms
