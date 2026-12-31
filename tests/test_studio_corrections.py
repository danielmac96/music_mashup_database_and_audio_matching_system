"""What a Studio rating teaches beyond its star (matcher/corrections.py, readme
§5.8): the verdict describes the mashup as it was heard, and the version that
had been suggested is a weaker example that needed changing."""
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from matcher import corrections  # noqa: E402


def _lane(role, song, was=0, now=0):
    return {"role": role, "song_id": song, "stem": "x",
            "suggested": {"semitones": was}, "final": {"semitones": now}}


def _mix(v=1, b=2, was=0, now=0, beats=0.0, armed=(0, 1), at=(30.0, 40.0)):
    return {"v": 1, "suggested_sections": {"vocal": armed[0], "bed": armed[1]},
            "timing": {"vocal_sec": at[0], "bed_sec_suggested": at[1],
                       "bed_sec": at[1] + beats * 0.5, "shift_sec": beats * 0.5,
                       "shift_beats": beats},
            "lanes": [_lane("vocal", v), _lane("bed", b, was, now)]}


def _row(mix, vs=0, bs=1, rating=5):
    return {"vocal_song_id": 1, "inst_song_id": 2, "vocal_section": vs,
            "inst_section": bs, "rating": rating, "mix": mix}


# ── reading one rating ───────────────────────────────────────────────────────

def test_a_mashup_rated_as_suggested_is_no_correction():
    assert corrections.read(_row(_mix())) is None
    # A few ms, or a beat, is a nudge: the same bar.
    assert corrections.read(_row(_mix(beats=0.1))) is None
    assert corrections.read(_row(_mix(beats=1.0))) is None


def test_a_new_key_bar_or_section_is_one():
    key = corrections.read(_row(_mix(was=1, now=-2)))
    assert (key.shift, key.bed_sec, key.suggested) == (-2, None, (1, 2, 0, 1))
    bar = corrections.read(_row(_mix(beats=16.0)))
    assert (bar.shift, bar.vocal_sec, bar.bed_sec) == (None, 30.0, 48.0)
    sec = corrections.read(_row(_mix(armed=(0, 3))))
    assert sec.key == (1, 2, 0, 1) and sec.suggested == (1, 2, 0, 3)


def test_moving_both_lanes_by_the_same_amount_changes_no_key():
    mix = _mix()
    for lane in mix["lanes"]:
        lane["final"]["semitones"] = 2
    assert corrections.read(_row(mix)) is None


def test_what_was_never_suggested_teaches_nothing_extra():
    mix = _mix(now=3)
    mix["lanes"][1]["suggested"] = None
    assert corrections.read(_row(mix)) is None
    assert corrections.read(_row({**_mix(now=3), "suggested_sections": None})) is None


# ── through training, on a scored library ────────────────────────────────────

@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("corrections")
    mp = pytest.MonkeyPatch()
    for name, sub in (("DB_PATH", "mashup.db"), ("AUDIO_ROOT", "audio"),
                      ("SETTINGS_DIR", "settings"), ("DATA_DIR", "data")):
        mp.setenv(f"MASHUP_{name}", str(out / sub))
    from scripts import synth_library
    synth_library.generate(out, 40, seed=5, planted=4)
    import config
    import database.models as models
    import matcher.match as match
    import matcher.learning as learning
    mods = (config, models, match, learning)
    for m in mods:
        importlib.reload(m)
    from test_original_match import _put_bars
    _put_bars(models)
    match.score_all_pairs()
    yield models, learning
    mp.undo()
    for m in mods:
        importlib.reload(m)


@pytest.fixture
def judged(lib):
    models, learning = lib

    def wipe():
        conn = models.get_conn(models.DB_PATH)
        for t in ("pair_feedback", "studio_ratings", "models"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("DELETE FROM app_prefs WHERE key='learning_state'")
        conn.commit()
        conn.close()
    wipe()
    yield models, learning
    wipe()


def _stored(models, where="score_original IS NOT NULL"):
    conn = models.get_conn(models.DB_PATH)
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM mashup_candidates WHERE combo_type='vocal_over_instrumental' "
            f"AND {where} ORDER BY score_total DESC, id")]
    finally:
        conn.close()


def _rate(models, row, mix, rating=5, bs=None):
    models.upsert_pair_feedback(
        row["vocal_song_id"], row["inst_song_id"], None, rating=rating,
        vocal_section=row["vocal_section_idx"],
        inst_section=row["inst_section_idx"] if bs is None else bs,
        mix=models.clean_studio_mix(mix))


def _as_mix(row, **kw):
    return _mix(row["vocal_song_id"], row["inst_song_id"],
                armed=(row["vocal_section_idx"], row["inst_section_idx"]),
                at=(row["alignment_downbeat"], row["bed_landing_sec"]), **kw)


def _examples(data):
    names = data["feature_names"]
    return [(str(s), int(y), round(float(w), 3), dict(zip(names, x)))
            for s, y, w, x in zip(data["src"], data["y"], data["w"], data["X"])]


def test_a_loved_correction_is_the_example_and_the_suggestion_a_weaker_one(judged):
    models, learning = judged
    row = _stored(models)[0]
    was, now = row["original_shift"], row["original_shift"] + 3
    _rate(models, row, _as_mix(row, was=was, now=now))
    [good, bad] = _examples(learning.training_set(models.DB_PATH))
    assert good[:3] == ("strong", 1, 1.0) and bad[:3] == ("corrected", 0, 0.3)
    # The good one is the pair in the key it was heard in …
    assert good[3]["abs_bed_shift"] == abs(now)
    assert good[3]["original_notes"] < bad[3]["original_notes"]
    # … the other is the stored row, as it was suggested.
    assert bad[3]["original_notes"] == row["original_notes"]
    assert bad[3]["rule_score"] == row["score_rule"]


def test_an_unpriced_correction_is_not_also_its_own_bad_example(judged, monkeypatch):
    """When what was heard cannot be priced, the verdict falls back to the stored
    row — the suggestion itself — so that row is not taught as bad as well."""
    models, learning = judged
    row = _stored(models)[0]
    _rate(models, row, _as_mix(row, was=row["original_shift"], now=row["original_shift"] + 3))
    monkeypatch.setattr(learning, "_heard", lambda c, db: None)
    [good] = _examples(learning.training_set(models.DB_PATH))
    assert good[:3] == ("strong", 1, 1.0)
    assert good[3]["rule_score"] == row["score_rule"]


def test_another_bar_is_priced_where_it_was_heard(judged):
    models, learning = judged
    from matcher.overlay import build
    row = _stored(models)[0]
    got = build(row["inst_song_id"], row["vocal_song_id"], row["vocal_section_idx"],
                row["inst_section_idx"])
    there = next(p for p in got["placements"] if p["offset_bars"] == 1)
    mix = _as_mix(row)
    mix["timing"].update(bed_sec=there["bed_landing_sec"], shift_beats=4.0)
    _rate(models, row, mix)
    good = _examples(learning.training_set(models.DB_PATH))[0][3]
    for col in ("score_original", "original_notes", "score_timing", "score_section"):
        assert good[col] == pytest.approx(there[col]), col
    assert good["rule_score"] == pytest.approx(there["score_total"])


def test_an_unmoved_correction_prices_the_stored_row(judged):
    """The pricing is the scorer's own: with nothing forced it is the row."""
    models, _learning = judged
    for row in _stored(models)[:10]:
        key = tuple(row[k] for k in ("vocal_song_id", "inst_song_id",
                                     "vocal_section_idx", "inst_section_idx"))
        got = corrections.heard_row(corrections.Correction(key, key, 5, None, None, None),
                                    models.DB_PATH)
        for col in ("score_total", "score_key", "score_original", "bed_landing_sec",
                    "score_effort"):
            assert got[col] == row[col], col


def test_a_disliked_or_middling_correction_says_nothing_about_the_suggestion(judged):
    models, learning = judged
    a, b = _stored(models)[:2]
    _rate(models, a, _as_mix(a, was=a["original_shift"], now=a["original_shift"] + 3), rating=1)
    _rate(models, b, _as_mix(b, was=b["original_shift"], now=b["original_shift"] + 3), rating=3)
    assert {e[0] for e in _examples(learning.training_set(models.DB_PATH))} == {"strong"}


def test_a_later_star_in_the_pair_list_or_a_cleared_one_wins(judged):
    models, _learning = judged
    row = _stored(models)[0]
    _rate(models, row, _as_mix(row, was=0, now=3))
    conn = models.get_conn(models.DB_PATH)
    try:
        assert len(corrections.standing(conn)) == 1
        # Rated again, as suggested: nothing was corrected any more.
        _rate(models, row, _as_mix(row))
        assert corrections.standing(conn) == {}
        _rate(models, row, _as_mix(row, was=0, now=3))
        conn.execute("UPDATE pair_feedback SET created_at = datetime('now', '+1 hour')")
        conn.commit()
        assert corrections.standing(conn) == {}         # a newer star from the dock
        conn.execute("UPDATE pair_feedback SET created_at = datetime('now', '-1 hour')")
        conn.execute("UPDATE studio_ratings SET cleared_at = datetime('now')")
        conn.commit()
        assert corrections.standing(conn) == {}
    finally:
        conn.close()


def test_your_own_verdict_on_the_suggested_pairing_stands(judged):
    models, learning = judged
    row = _stored(models)[0]
    other = next(s["section_index"] for s in models.get_sections(
        row["inst_song_id"], db_path=models.DB_PATH)
        if s["section_index"] != row["inst_section_idx"] and s.get("downbeats"))
    _rate(models, row, _as_mix(row), bs=other)          # slid onto another section
    kinds = [e[0] for e in _examples(learning.training_set(models.DB_PATH))]
    assert kinds == ["strong", "corrected"]
    models.upsert_pair_feedback(row["vocal_song_id"], row["inst_song_id"], None, rating=4,
                                vocal_section=row["vocal_section_idx"],
                                inst_section=row["inst_section_idx"])
    kinds = [e[0] for e in _examples(learning.training_set(models.DB_PATH))]
    assert kinds == ["strong", "strong"]


def test_nothing_is_written_by_reading_them(judged):
    models, learning = judged
    row = _stored(models)[0]
    _rate(models, row, _as_mix(row, was=0, now=3))

    def dump():
        conn = models.get_conn(models.DB_PATH)
        try:
            return [tuple(map(tuple, conn.execute(f"SELECT * FROM {t}")))
                    for t in ("pair_feedback", "studio_ratings", "mashup_candidates")]
        finally:
            conn.close()
    before = dump()
    learning.training_set(models.DB_PATH)
    assert dump() == before


def test_a_model_trained_on_older_features_is_retrained_once_and_sets_no_bar(judged):
    models, learning = judged
    conn = models.get_conn(models.DB_PATH)
    conn.execute(
        "INSERT INTO models (name, version, algo, metrics_json, feature_names_json, "
        "file_path, active, kind, alpha, n_strong, auc_strong) "
        "VALUES (?, 1, 'hgb', '{}', ?, '/nowhere', 1, ?, 0.5, 40, 1.0)",
        (learning.MODEL_NAME, json.dumps(["bpm_score", "bed_label_drop"]),
         learning.MODEL_NAME))
    conn.commit()
    conn.close()
    assert learning.active_blender(models.DB_PATH) is None      # never applied
    cfg = {**learning.settings(), "auto": True}
    assert learning.retrain_due(models.DB_PATH, cfg) == "the features changed"
    rows = _stored(models)
    for k, r in enumerate(rows[:30] + rows[-30:]):
        models.upsert_pair_feedback(r["vocal_song_id"], r["inst_song_id"], None,
                                    rating=5 if k < 30 else 1,
                                    vocal_section=r["vocal_section_idx"],
                                    inst_section=r["inst_section_idx"])
    out = learning.train(models.DB_PATH, activate=False)
    assert out["trained"] and out["metrics"]["gate"]["mode"] in ("first", "rule")
    # Even though the old model is still the active one, it is due only once.
    assert learning.retrain_due(models.DB_PATH, {**cfg, "min_strong": 999}) is None
