"""The original match (matcher/original.py, readme §5.7): a new bed compared,
bar for bar, with the instrumental the vocal was written over. It finds the
transpose and the landing bar, says nothing where it was not measured, and
every screen prices it as the library run does."""
import importlib
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from matcher import original  # noqa: E402
from matcher.section_score import ORIGINAL_TYPICAL, slot_fit  # noqa: E402

BAR = 2.0
RNG = np.random.default_rng(4)
# Sixteen bars of chords, no two alike.
CHORDS = RNG.random((16, 2, 12)) ** 3


def _bars(notes, start=0.0, level=None):
    n = len(notes)
    return original.SongBars(
        start + BAR * np.arange(n),
        np.round(255 * notes / notes.max(axis=2, keepdims=True)).astype(np.uint8),
        np.full(n, 200, np.uint8) if level is None else level)


def _compare(own, new, bars=(0, 1, 2, 3, 8), rate=1.0, start=0.0):
    lands = [start + BAR * rate * k for k in bars]
    return original.compare(own, new, 0.0, 16 * BAR, lands,
                            start + BAR * rate * len(new.level), rate)


def test_a_bed_with_the_originals_chords_matches_and_another_does_not():
    own = _bars(CHORDS)
    same = _compare(own, _bars(CHORDS)).at(0)
    other = _compare(own, _bars(RNG.random((16, 2, 12)) ** 3)).at(0)
    assert same["notes"] > 0.95 and same["shift"] == 0 and same["level"] == pytest.approx(1.0)
    assert other["notes"] < same["notes"] - 0.3
    assert same["confidence"] > other["confidence"]


@pytest.mark.parametrize("st", [-3, -1, 0, 2, 5])
def test_the_transpose_is_the_one_that_puts_the_bed_back(st):
    # The bed is the original moved by -st, so moving it st restores it.
    got = _compare(_bars(CHORDS), _bars(np.roll(CHORDS, -st, axis=2))).at(0)
    assert got["shift"] == st and got["notes"] > 0.95


def test_the_landing_bar_is_found_and_only_when_the_notes_insist():
    own = _bars(CHORDS)
    late = _bars(np.concatenate([RNG.random((2, 2, 12)) ** 3, CHORDS]))
    assert _compare(own, late).order((0, 1, 2, 3, 8))[0] == 2
    # A bed that repeats every bar is as good anywhere: it stays on its first.
    flat = _bars(np.repeat(CHORDS[:1], 24, axis=0))
    assert _compare(own, flat).order((0, 1, 2, 3, 8))[0] == 0


def test_a_conformed_bed_is_read_at_its_own_speed():
    own = _bars(CHORDS)
    slow = original.SongBars(10.0 + BAR * 1.04 * np.arange(16),
                             np.round(255 * CHORDS / CHORDS.max(2, keepdims=True)),
                             np.full(16, 200))
    assert _compare(own, slow, rate=1.04, start=10.0).at(0)["notes"] > 0.95


def test_unmeasured_is_none_and_takes_a_typical_match():
    own = _bars(CHORDS)
    assert original.compare(None, own, 0.0, 32.0, [0.0], 32.0, 1.0) is None
    assert original.compare(own, None, 0.0, 32.0, [0.0], 32.0, 1.0) is None
    assert original.compare(own, own, 0.0, 4.0, [0.0], 32.0, 1.0) is None     # two bars
    short = _compare(own, _bars(CHORDS), bars=(0, 14))
    assert short.at(1) is None and short.order((0, 14)) == [0]
    assert slot_fit(0.8, None, 0.2, None, 0.3) == slot_fit(0.8, None, 0.2, ORIGINAL_TYPICAL, 0.3)
    # Off, the fit is what it was before the term existed, to the bit.
    assert slot_fit(0.8137, 0.61, 0.2, 0.9, 0.0) == (1.0 - 0.2) * 0.8137 + 0.2 * 0.61


class _Frames:
    step = 0.05

    def __init__(self, chroma, rms):
        self.chroma, self._n = chroma, chroma.shape[1]
        from analysis.timeseries import CURVE_ROWS
        self.curves = np.zeros((len(CURVE_ROWS), self._n))
        self.curves[CURVE_ROWS.index("rms")] = rms

    def n_frames(self):
        return self._n


def test_bars_are_averaged_from_the_stored_frames():
    per_bar = int(BAR / _Frames.step)
    chroma = np.repeat(CHORDS[:, 0].T, per_bar, axis=1)
    rms = np.repeat(np.r_[np.full(8, 0.1), np.full(8, 0.4)], per_bar)
    lines = original.bar_lines([
        {"downbeats": list(BAR * np.arange(8))},
        {"downbeats": list(BAR * np.arange(7, 16) + 0.001)}])   # a shared line, once
    assert len(lines) == 16
    got = original.measure(lines, _Frames(chroma, rms), None)
    want = CHORDS[:, 0] / CHORDS[:, 0].max(axis=1, keepdims=True)
    assert np.abs(got["notes"][:, 0] / 255.0 - want).max() < 0.05      # an edge frame
    assert not got["notes"][:, 1].any()                          # no bass stem
    assert got["level"][12] == 255 and got["level"][3] == pytest.approx(64, abs=2)
    assert original.measure(lines, None, None) is None


# ── through the scorer ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """A scored synthetic library with bars for every song but one."""
    from scripts import synth_library
    out = tmp_path_factory.mktemp("orig")
    with pytest.MonkeyPatch.context() as mp:
        for k, v in {"MASHUP_DB_PATH": out / "mashup.db", "MASHUP_AUDIO_ROOT": out / "audio",
                     "MASHUP_DATA_DIR": out / "data", "MASHUP_SETTINGS_DIR": out / "set"}.items():
            mp.setenv(k, str(v))
        import config
        import database.models as models
        import matcher.match as match
        for m in (config, models, match):
            importlib.reload(m)
        synth_library.generate(str(out), 40, 11, 4, force=True)
        _put_bars(models, skip=5)
        match.score_all_pairs()
        yield models, match, out
    for m in (config, models, match):
        importlib.reload(m)


def _put_bars(models, skip=None):
    from database import alignment
    rng = np.random.default_rng(2)
    palette = rng.random((6, 8, 2, 12)) ** 3                     # six progressions
    rows = []
    conn = models.get_conn(models.DB_PATH)
    ids = [r[0] for r in conn.execute("SELECT id FROM songs ORDER BY id")]
    conn.close()
    for sid in ids:
        if sid == skip:
            continue
        secs = models.get_sections(sid, db_path=models.DB_PATH)
        lines = original.bar_lines(secs)
        prog = np.roll(palette[sid % 6], sid % 12, axis=2)
        notes = np.stack([prog[k % 8] for k in range(len(lines))])
        rows.append({"song_id": sid, "version": original.VERSION,
                     "grid_key": original.grid_key(lines), "frames_key": "test",
                     "starts": lines,
                     "notes": np.round(255 * notes / notes.max(2, keepdims=True)).astype(np.uint8),
                     "level": rng.integers(100, 255, len(lines)).astype(np.uint8)})
    alignment.put_song_bars(rows, db_path=models.DB_PATH)


def _rows(models, where="1=1"):
    conn = models.get_conn(models.DB_PATH)
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM mashup_candidates WHERE combo_type='vocal_over_instrumental' "
            f"AND {where} ORDER BY score_total DESC, id")]
    finally:
        conn.close()


def test_the_run_stores_it_and_the_transpose_follows(library):
    models, _match, _out = library
    rows = _rows(models)
    measured = [r for r in rows if r["score_original"] is not None]
    assert len(measured) > len(rows) * 0.8
    assert all(r["harmonic_shift"] == r["original_shift"] for r in measured)
    assert all(0.0 <= r["score_original"] <= 1.0 for r in measured)
    # The song without bars is unmeasured, never zero.
    alone = [r for r in rows if 5 in (r["vocal_song_id"], r["inst_song_id"])]
    assert alone and all(r["score_original"] is None and r["original_shift"] is None
                         for r in alone)
    # The same progression (moved to another key) outscores a different one.
    same = [r["original_notes"] for r in measured
            if (r["vocal_song_id"] - r["inst_song_id"]) % 6 == 0]
    diff = [r["original_notes"] for r in measured
            if (r["vocal_song_id"] - r["inst_song_id"]) % 6]
    if same:
        assert np.mean(same) > np.mean(diff) + 0.2


def test_segments_the_overlay_and_a_forced_score_price_it_alike(library):
    models, match, _out = library
    from matcher import overlay, segment_match
    def segment_of(r):
        return next(x["id"] for x in models.get_sections(r["vocal_song_id"], db_path=models.DB_PATH)
                    if x["section_index"] == r["vocal_section_idx"])
    picked = _rows(models, "score_original IS NOT NULL")[::40][:6]
    assert picked
    for r in picked:
        # Segments, made to score live rather than read the stored rows.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(models, "candidates_for_pairs", lambda *a, **k: {})
            got = segment_match.rank_partners(
                segment_of(r), "vocal", limit=2000, db_path=models.DB_PATH)
        live = next(x for x in got["rows"] if x["inst_song_id"] == r["inst_song_id"]
                    and x["inst_section_idx"] == r["inst_section_idx"])
        built = overlay.build(r["inst_song_id"], r["vocal_song_id"],
                              r["vocal_section_idx"], r["inst_section_idx"],
                              db_path=models.DB_PATH)
        home = next(p for p in built["placements"] if p["offset_bars"] == 0)
        for col in ("score_total", "score_section", "harmonic_shift", "score_key",
                    "bed_landing_sec", *models.ORIGINAL_COLUMNS):
            assert live[col] == r[col], col
            assert home[col] == r[col], col


def test_the_plan_plays_the_same_transpose(library):
    models, _match, _out = library
    from matcher.plan import build_mashup_plan
    r = _rows(models, "score_original IS NOT NULL")[0]
    plan = build_mashup_plan(r["vocal_song_id"], r["inst_song_id"], db_path=models.DB_PATH,
                             vocal_section_idx=r["vocal_section_idx"],
                             inst_section_idx=r["inst_section_idx"])
    opt = next(o for o in plan["section_options"]
               if o["vocal_section_idx"] == r["vocal_section_idx"]
               and o["inst_section_idx"] == r["inst_section_idx"])
    assert opt["harmonic_shift"] == r["original_shift"]
    assert opt["alignment_offset"] == r["alignment_offset"]


def test_a_pruned_run_keeps_what_pricing_every_pair_keeps(library, monkeypatch):
    models, match, _out = library
    monkeypatch.setenv("MASHUP_MAX_CANDIDATE_ROWS", "120")
    monkeypatch.setenv("MASHUP_RESERVE_PARTNERS", "0")
    skip = {"id", "created_at", "scored_at"}

    def table():
        return [{k: v for k, v in r.items() if k not in skip} for r in _rows(models)]
    try:
        assert match.score_all_pairs()["_pruned"]
        pruned = table()
        monkeypatch.setattr(match, "PRUNE_RUNS", False)
        match.score_all_pairs()
        assert table() == pruned and len(pruned) == 120
    finally:
        monkeypatch.undo()
        match.score_all_pairs()


def test_weight_zero_switches_the_whole_comparison_off(library, monkeypatch):
    models, match, _out = library
    monkeypatch.setenv("MASHUP_ORIGINAL_WEIGHT", "0")
    try:
        match.score_all_pairs()
        assert all(r["score_original"] is None for r in _rows(models))
    finally:
        monkeypatch.undo()
        match.score_all_pairs()


def test_stored_bars_are_reused_until_the_grid_or_the_stems_change(library, monkeypatch):
    models, _match, _out = library
    from database import alignment
    secs = models.get_sections(1, db_path=models.DB_PATH)
    calls = []
    made = {"starts": original.bar_lines(secs),
            "notes": np.zeros((len(original.bar_lines(secs)), 2, 12), np.uint8),
            "level": np.zeros(len(original.bar_lines(secs)), np.uint8)}
    monkeypatch.setattr(original, "_from_sidecars",
                        lambda *a: calls.append(a[0]) or made)
    frames = {1: {"key": "test", "pipeline": "unified_4stem"}}
    real = alignment.song_bars
    monkeypatch.setattr(alignment, "song_bars",
                        lambda ids, db_path=None: (real(ids, db_path=db_path)[0], frames))
    put = []
    monkeypatch.setattr(alignment, "put_song_bars", lambda rows, db_path=None: put.extend(rows))
    read = lambda s=secs: original.bars_for_songs([1], lambda _i: s, db_path=models.DB_PATH)  # noqa: E731
    assert read()[1] is not None and not calls                    # as stored
    frames[1]["key"] = "other stems"
    read()
    frames[1]["key"] = "test"
    read(secs[1:])                                                # other bar lines
    assert calls == [1, 1] and [r["frames_key"] for r in put] == ["other stems", "test"]


def test_migration_fourteen_only_adds(tmp_path):
    from database import schema
    conn = sqlite3.connect(tmp_path / "m.db")
    try:
        schema.apply(conn)
        cols = {r[1]: r for r in conn.execute("PRAGMA table_info(mashup_candidates)")}
        assert all(cols[name][3] == 0 for name, _k in schema._ORIGINAL_COLUMNS)
        schema._original_match(conn)                              # idempotent
        assert {r[1] for r in conn.execute("PRAGMA table_info(song_bars)")} >= {
            "song_id", "grid_key", "frames_key", "notes", "level"}
        body = (ROOT / "database" / "schema.py").read_text(encoding="utf-8") \
            .split("def _original_match")[1].split("\nMIGRATIONS")[0]
        for word in ("DROP", "DELETE", "pair_feedback", "executescript"):
            assert word not in body
    finally:
        conn.close()
