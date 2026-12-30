"""The learned scorer's serving half: the active model's bundle
(matcher/model_scorer.py), the documented mix pairs a library may still hold
(matcher/features._documented_pairs), and the feature terms both read.

sqlite + numpy + scikit-learn only — no audio, no network. Training itself is
tests/test_learning.py.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture()
def db_path(tmp_path, monkeypatch):
    p = tmp_path / "test.db"
    monkeypatch.setenv("MASHUP_DB_PATH", str(p))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    return p


def _add_song(db_path, k, *, bpm, camelot):
    """A song with both a vocals and an instrumental feature row (analysed)."""
    from database.models import upsert_features, upsert_song
    sid = upsert_song(f"Song {k}", f"Artist {k}", f"u://{k}", 240,
                      status="analysed", db_path=db_path)
    for stem in ("vocals", "instrumental"):
        upsert_features(sid, stem, {
            "bpm": bpm, "key": "C", "mode": "major", "camelot": camelot,
            "loudness_rms": 0.1 + 0.01 * k, "energy": 0.5,
            "mfcc": [float(k)] * 13, "spectral_centroid": 2000.0,
            "spectral_rolloff": 4000.0, "zero_crossing_rate": 0.05,
        }, db_path=db_path)
    return sid


def _add_mix_track(conn, mix_id, pos, song_id, is_overlay, *,
                   status="manual", score=None, dur=None):
    cur = conn.execute(
        "INSERT INTO mix_tracks (mix_id, position, is_overlay, artist, title, "
        "link_url, resolve_status, resolve_score, resolve_duration_secs, song_id) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (mix_id, pos, int(is_overlay), "A", f"T{pos}", "u://link",
         status, score, dur, song_id))
    return cur.lastrowid


def _document_pair(conn, mix_id, pos, vocal_song, inst_song, *,
                   vocal_status="manual", vocal_score=None, vocal_dur=None):
    """Insert a bed + overlay mix_track and the mashup_pairs row linking them."""
    bed_id = _add_mix_track(conn, mix_id, pos, inst_song, is_overlay=False)
    overlay_id = _add_mix_track(conn, mix_id, pos + 1, vocal_song, is_overlay=True,
                                status=vocal_status, score=vocal_score, dur=vocal_dur)
    conn.execute(
        "INSERT INTO mashup_pairs (mix_id, inst_mix_track_id, vocal_mix_track_id) "
        "VALUES (?,?,?)", (mix_id, bed_id, overlay_id))
    return bed_id, overlay_id


@pytest.fixture()
def seeded(db_path):
    """6 analysed songs, 3 trusted documented positives, 1 low-confidence
    (excluded) documented pair."""
    from database.models import get_conn, init_db
    init_db(db_path)
    ids = {k: _add_song(db_path, k, bpm=120.0 + k, camelot="8A") for k in range(1, 7)}

    conn = get_conn(db_path)
    try:
        mix_id = conn.execute(
            "INSERT INTO mixes (title, import_method) VALUES ('BBM 27','paste')"
        ).lastrowid
        # Trusted positives (manual links).
        _document_pair(conn, mix_id, 0, ids[1], ids[2])
        _document_pair(conn, mix_id, 2, ids[3], ids[4])
        _document_pair(conn, mix_id, 4, ids[5], ids[6])
        # Low-confidence auto link on the vocal side → excluded from positives,
        # and (crucially) also excluded from the negative pool.
        _document_pair(conn, mix_id, 6, ids[1], ids[4],
                       vocal_status="auto", vocal_score=0.40, vocal_dur=200.0)
        conn.commit()
    finally:
        conn.close()
    return db_path, ids


# ── documented mix pairs ──────────────────────────────────────────────────────

def test_stored_mix_pairs_stay_positives_behind_the_trust_gate(seeded):
    """The Mixes screen is gone; the mixes a library imported are not. Their
    documented pairs still train the ranker, a low-confidence link never as a
    positive, and never as a sampled negative either."""
    from database.models import get_conn
    from matcher.features import _documented_pairs
    db_path, ids = seeded
    conn = get_conn(db_path)
    try:
        positives, documented = _documented_pairs(conn)
    finally:
        conn.close()
    assert {(v, i) for v, i, _mix in positives} == {
        (ids[1], ids[2]), (ids[3], ids[4]), (ids[5], ids[6])}
    assert documented - {(v, i) for v, i, _mix in positives} == {(ids[1], ids[4])}


# ── serve ─────────────────────────────────────────────────────────────────────

def _activate_model(db_path):
    """A small model with no verdicts behind it, saved, registered and active
    — then loaded the way every reader loads it."""
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from database.models import get_all_features, get_conn
    from matcher.features import FEATURE_NAMES, features_to_row, pair_features
    from matcher.model_scorer import load_active_model

    vocals = get_all_features(stem_type="vocals", db_path=db_path)
    inst = get_all_features(stem_type="instrumental", db_path=db_path)
    X = np.array([features_to_row(pair_features(v, i, [], []))
                  for v in vocals for i in inst if v["song_id"] != i["song_id"]])
    y = np.arange(len(X)) % 2
    est = Pipeline([("scale", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000))]).fit(X, y)
    path = db_path.parent / "model.joblib"
    joblib.dump({"estimator": est, "feature_names": list(FEATURE_NAMES),
                 "version": "test v1", "metrics": {"roc_auc": 0.5}}, path)
    assert load_active_model(db_path=db_path) is None      # none active yet
    conn = get_conn(db_path)
    conn.execute("INSERT INTO models (name, version, algo, metrics_json, "
                 "feature_names_json, file_path, active) "
                 "VALUES ('test', 1, 'logreg', '{}', '[]', ?, 1)", (str(path),))
    conn.commit()
    conn.close()
    return load_active_model(db_path=db_path)


def test_model_score_batch_matches_one_at_a_time(seeded):
    """The bulk scorer is only safe if a batch of N is N calls to model_score.
    Library-wide scoring uses the batch form for every pair in the BPM window."""
    from matcher.features import pair_features
    from matcher.model_scorer import model_score, model_score_batch
    db_path, ids = seeded
    bundle = _activate_model(db_path)

    from database.models import get_all_features
    vocals = get_all_features(stem_type="vocals", db_path=db_path)
    inst = get_all_features(stem_type="instrumental", db_path=db_path)
    feats = [pair_features(v, i, [], []) for v in vocals for i in inst
             if v["song_id"] != i["song_id"]]
    assert len(feats) >= 6

    batched = model_score_batch(feats, bundle)
    assert batched == pytest.approx([model_score(f, bundle) for f in feats],
                                    abs=1e-12)
    assert model_score_batch([], bundle) == []


def test_an_on_off_model_no_longer_replaces_the_total(seeded):
    """Phase 2 (readme §5.8) retired the switch that replaced score_total with
    a model's probability and widened the gate for it. The rule picks and
    prices every row; a model only blends in through the shrinkage blend, and
    a model trained without verdicts behind it (this one) has α = 0 — every total stays the rule's, to the bit, and the gate
    is the rule's whatever is active."""
    from database.models import get_conn
    from matcher.match import score_all_pairs
    db_path, ids = seeded

    _add_song(db_path, 7, bpm=122.0, camelot="3B")   # key-gated at 0.55 either way
    _activate_model(db_path)
    heuristic = score_all_pairs(db_path=db_path, scorer="heuristic", key_min_score=0.55)
    rows_h = _rows(db_path)
    modelled = score_all_pairs(db_path=db_path, scorer="model", key_min_score=0.55)
    assert modelled["_scorer"] == "heuristic"
    assert len(modelled["vocal_over_instrumental"]) == len(heuristic["vocal_over_instrumental"])
    assert _rows(db_path) == rows_h
    conn = get_conn(db_path)
    rows = conn.execute("SELECT score_total, score_rule, model_prob, scorer "
                        "FROM mashup_candidates").fetchall()
    conn.close()
    assert rows and all(r["score_total"] == r["score_rule"] for r in rows)
    assert all(r["model_prob"] is None and r["scorer"] != "model" for r in rows)


def _rows(db_path):
    from database.models import get_conn
    conn = get_conn(db_path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(mashup_candidates)")
                if r[1] not in ("id", "created_at", "updated_at")]
        return [tuple(r) for r in conn.execute(
            f"SELECT {', '.join(cols)} FROM mashup_candidates ORDER BY id")]
    finally:
        conn.close()


def test_pinned_sections_drive_the_feature_vector():
    """A verdict is about the moment that was auditioned, so the section terms
    must describe those sections, not the ones build_pairings would pick."""
    from matcher.features import pair_features
    top = {"bpm": 120.0, "camelot": "8A"}
    bed = {"bpm": 120.0, "camelot": "8A"}
    top_sections = [
        {"section_index": 0, "start_sec": 0.0, "end_sec": 30.0,
         "label": "chorus", "energy": 0.9, "vocal_presence": 0.9},
        {"section_index": 1, "start_sec": 30.0, "end_sec": 60.0,
         "label": "verse", "energy": 0.2, "vocal_presence": 0.4},
    ]
    bed_sections = [
        {"section_index": 0, "start_sec": 0.0, "end_sec": 30.0,
         "label": "drop", "energy": 0.9, "vocal_presence": 0.0},
        {"section_index": 1, "start_sec": 30.0, "end_sec": 60.0,
         "label": "verse", "energy": 0.1, "vocal_presence": 0.0},
    ]
    default = pair_features(top, bed, top_sections, bed_sections)
    pinned = pair_features(top, bed, top_sections, bed_sections,
                           top_section_idx=1, bed_section_idx=1)
    # Default picks chorus-over-drop (vocal_presence 0.9); the pin picks the
    # quiet verse pair (0.4).
    assert default["top_section_vocal_presence"] == 0.9
    assert pinned["top_section_vocal_presence"] == 0.4
    assert pinned["hook_energy_delta"] != default["hook_energy_delta"]


def test_unresolvable_pin_falls_back_to_default_pick():
    """A stale section index (structure was re-detected since the verdict) must
    not blank the section terms."""
    from matcher.features import pair_features
    top = {"bpm": 120.0, "camelot": "8A"}
    bed = {"bpm": 120.0, "camelot": "8A"}
    top_sections = [{"section_index": 0, "start_sec": 0.0, "end_sec": 30.0,
                     "label": "chorus", "energy": 0.9, "vocal_presence": 0.9}]
    bed_sections = [{"section_index": 0, "start_sec": 0.0, "end_sec": 30.0,
                     "label": "drop", "energy": 0.8, "vocal_presence": 0.0}]
    default = pair_features(top, bed, top_sections, bed_sections)
    stale = pair_features(top, bed, top_sections, bed_sections,
                          top_section_idx=99, bed_section_idx=99)
    assert stale == default


def test_scores_stay_probabilities(seeded):
    from matcher.features import pair_features
    from matcher.model_scorer import model_score
    db_path, _ = seeded
    bundle = _activate_model(db_path)
    from database.models import get_all_features
    v = get_all_features(stem_type="vocals", db_path=db_path)[0]
    i = get_all_features(stem_type="instrumental", db_path=db_path)[0]
    p = model_score(pair_features(v, i, [], []), bundle)
    assert 0.0 <= p <= 1.0


def test_feature_contributions_explain_a_row(seeded):
    """Without a why, a plausible-looking list is indistinguishable from a good
    one — and you will not trust it enough to skip auditioning."""
    from matcher.features import pair_features
    from matcher.model_scorer import feature_contributions
    db_path, _ = seeded
    bundle = _activate_model(db_path)
    from database.models import get_all_features
    v = get_all_features(stem_type="vocals", db_path=db_path)[0]
    i = get_all_features(stem_type="instrumental", db_path=db_path)[0]
    reasons = feature_contributions(pair_features(v, i, [], []), bundle)
    assert len(reasons) <= 3
    for r in reasons:
        assert r["feature"] in bundle["feature_names"]
        assert r["direction"] in ("up", "down")
        assert r["weight"] >= 0


def test_contributions_are_empty_rather_than_invented():
    """A model shape with no usable coefficients must produce no explanation
    rather than a fabricated one."""
    from matcher.model_scorer import feature_contributions
    assert feature_contributions({}, {}) == []
    assert feature_contributions({"a": 1.0}, {"feature_names": ["a"],
                                              "estimator": object()}) == []


def test_surprise_terms_measure_distance_not_similarity():
    """Compatibility and contrast are different axes: tight on tempo and
    harmony, far on genre and era."""
    from matcher.features import surprise_terms
    same = surprise_terms({"genre": "House", "release_year": 2015},
                          {"genre": "House", "release_year": 2015})
    far = surprise_terms({"genre": "Indie Rock", "release_year": 2003},
                         {"genre": "Techno", "release_year": 2023})
    assert same["surprise_genre"] == pytest.approx(0.0)
    assert same["surprise_era"] == pytest.approx(0.0)
    assert far["surprise_genre"] == pytest.approx(1.0)
    assert far["surprise_era"] == pytest.approx(1.0)


def test_related_genres_are_near_not_far():
    """Free-text SoundCloud genres: "Future House" and "House" are neighbours."""
    from matcher.features import surprise_terms
    s = surprise_terms({"genre": "Future House"}, {"genre": "House"})
    assert 0.0 < s["surprise_genre"] < 1.0


def test_unknown_genre_or_era_is_neutral():
    from matcher.features import surprise_terms
    s = surprise_terms({}, {"genre": "House", "release_year": 2015})
    assert s["surprise_genre"] == 0.5 and s["surprise_era"] == 0.5


def test_there_is_no_separate_gate_for_a_model():
    """The model path's wider tempo gate went with the on/off switch: a model
    can only re-rank what the rule's gate let through (readme §5.8)."""
    import config
    assert not hasattr(config, "BPM_MAX_DIFF_MODEL")
    assert "bpm_max_diff_model" not in config._TUNABLE_FLOATS
