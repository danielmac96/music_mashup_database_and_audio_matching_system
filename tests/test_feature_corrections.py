"""A BPM, key or bar 1 set by hand outlives every later analysis (readme §7)."""
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

ANALYSED = {"bpm": 64.0, "bpm_confidence": 0.8, "key": "C", "mode": "major",
            "camelot": "8B", "key_confidence": 0.5, "beat_phase": 0}
BEATS = [0.5 + i * 0.5 for i in range(32)]


@pytest.fixture()
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    import config
    importlib.reload(config)
    from database import models
    importlib.reload(models)
    models.init_db()
    return models


def _song(models, name="t"):
    sid = models.upsert_song(name, "A", f"https://sc/{name}", 200, status="analysed")
    _analyse(models, sid)
    return sid


def _analyse(models, sid, beats=BEATS, **values):
    for stem in ("full", "vocals", "instrumental"):
        models.upsert_features(sid, stem, {**ANALYSED, **values, "beat_times": list(beats)})


def _rows(models, sid):
    return [models.get_features_for_song(sid, s) for s in ("full", "vocals", "instrumental")]


def test_a_corrected_bpm_and_key_survive_reanalysis_on_every_stem(models):
    sid = _song(models)
    models.update_features_manual(sid, bpm=128.0, key="A", mode="minor")
    _analyse(models, sid, bpm=64.1)
    for r in _rows(models, sid):
        assert (r["bpm"], r["key"], r["mode"], r["camelot"]) == (128.0, "A", "minor", "8A")
        assert r["bpm_confidence"] == 0.8      # a measurement, still the analyser's


def test_a_field_the_editor_sent_unchanged_is_not_a_correction(models):
    """The editor sends BPM, key and mode together. Fixing the BPM must not
    freeze the key the analyser may later read better."""
    sid = _song(models)
    models.update_features_manual(sid, bpm=128.0, key="C", mode="major")
    _analyse(models, sid, key="G", camelot="9B")
    assert [(r["bpm"], r["key"]) for r in _rows(models, sid)] == [(128.0, "G")] * 3


def test_a_second_correction_keeps_the_first(models):
    sid = _song(models)
    models.update_features_manual(sid, bpm=128.0)
    models.update_features_manual(sid, mode="minor")
    models.update_features_manual(sid, bpm=126.0)
    _analyse(models, sid)
    full = models.get_features_for_song(sid, "full")
    assert (full["bpm"], full["key"], full["mode"], full["camelot"]) == (126.0, "C", "minor", "5A")


def test_bar_one_is_found_again_on_a_new_grid_and_only_on_its_stem(models):
    sid = _song(models)
    assert models.set_beat_phase(sid, "vocals", 2) == 1        # the beat at 1.5 s
    _analyse(models, sid)
    assert [r["beat_phase"] for r in _rows(models, sid)] == [0, 2, 0]
    # The new grid starts one beat earlier, so the same moment is beat 3.
    _analyse(models, sid, beats=[0.01] + [b + 0.01 for b in BEATS])
    assert [r["beat_phase"] for r in _rows(models, sid)] == [0, 3, 0]


def test_different_audio_and_deletion_drop_the_corrections(models):
    a, b = _song(models, "a"), _song(models, "b")
    for sid in (a, b):
        models.update_features_manual(sid, bpm=128.0)
    models.update_song_url(a, "https://sc/other")
    _analyse(models, a)
    assert models.get_features_for_song(a, "full")["bpm"] == 64.0
    models.delete_song(b)
    conn = models.get_conn()
    assert conn.execute("SELECT COUNT(*) FROM feature_corrections").fetchone()[0] == 0
    conn.close()


@pytest.mark.parametrize("typed,allin1,used", [
    (128.0, 127.96, 127.96),      # the same tempo written short: the grid's own
    (128.0, 124.0, 128.0),        # inside the 6 % band, but the user disagrees
    (None, 124.0, 124.0),
])
def test_allin1_does_not_override_a_bpm_set_by_hand(models, monkeypatch, typed, allin1, used):
    from database import alignment
    from matcher import match
    sid = _song(models)
    _analyse(models, sid, bpm=126.0)
    if typed:
        models.update_features_manual(sid, bpm=typed)
    monkeypatch.setattr(alignment, "allin1_bpm_by_song", lambda ids, db_path=None: {sid: allin1})
    full = match._full_by_song(models.get_all_features(stem_type="full", db_path=models.DB_PATH),
                               db_path=models.DB_PATH)
    assert full[sid]["bpm"] == used


def test_upgrading_recovers_the_corrections_the_rows_still_show(models):
    from database import schema
    seen = {"bpm_candidates_json": json.dumps({"rhythm_degara": 64.02, "percival": 128.0}),
            "key_candidates_json": json.dumps({"edma": ["C", "major", 0.7],
                                               "temperley": ["A", "minor", 0.6]})}
    untouched, both, unread = (_song(models, n) for n in "xyz")
    for sid in (untouched, both):
        models.update_features_extras(sid, "full", {"analyzer": "essentia", **seen})
    models.update_features_manual(both, bpm=128.0, key="A", mode="minor")
    conn = models.get_conn()
    before = [tuple(r) for r in conn.execute("SELECT * FROM features ORDER BY id")]
    conn.execute("DROP TABLE feature_corrections")       # as a version 14 library has it
    schema._feature_corrections(conn)
    schema._feature_corrections(conn)                    # idempotent
    conn.commit()
    got = [tuple(r) for r in conn.execute(
        "SELECT song_id, bpm, key, mode FROM feature_corrections")]
    assert got == [(both, 128.0, "A", "minor")]
    assert before == [tuple(r) for r in conn.execute("SELECT * FROM features ORDER BY id")]
    conn.close()
