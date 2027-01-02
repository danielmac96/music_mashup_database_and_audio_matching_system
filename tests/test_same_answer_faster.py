"""Speed-ups that must not change an answer: the Library's pair summary is kept
until the pairs change, and the model's matrix is built in one call."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture()
def lib(tmp_path, monkeypatch):
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    import config
    importlib.reload(config)
    from database import models
    importlib.reload(models)
    from api.routes import tracks
    importlib.reload(tracks)
    models.init_db()
    ids = [models.upsert_song(title=t, artist="A", source_url=f"https://sc/{t}") for t in "abcd"]
    return models, tracks, ids


def _pair(models, v, b, total, combo="vocal_over_instrumental"):
    conn = models.get_conn()
    conn.execute("INSERT INTO mashup_candidates (combo_type, vocal_song_id, inst_song_id, "
                 "score_total) VALUES (?,?,?,?)", (combo, v, b, total))
    conn.commit()
    conn.close()


def _sql(models, *statements):
    conn = models.get_conn()
    for s in statements:
        conn.execute(s)
    conn.commit()
    conn.close()


def test_the_pair_summary_is_kept_until_a_pair_changes(lib):
    models, tracks, (a, b, c, d) = lib
    _pair(models, a, b, 0.5)
    _pair(models, a, c, 0.7)

    def both():
        kept = tracks._mash_summary_by_song()
        tracks._PAIR_SUMMARY.clear()
        assert kept == tracks._mash_summary_by_song()
        return kept[0]
    assert both()[a]["as_vocal"] == 2
    key = next(iter(tracks._PAIR_SUMMARY))
    models.hide_pair(a, b)                                  # a write that moves no pair
    tracks._mash_summary_by_song()
    assert list(tracks._PAIR_SUMMARY) == [key]
    _pair(models, a, d, 0.6)
    assert both()[a]["as_vocal"] == 3
    _sql(models, f"UPDATE mashup_candidates SET score_total=0.9 WHERE inst_song_id={b}")
    assert both()[b]["best_pct_bed"] == 1.0
    _sql(models, f"DELETE FROM mashup_candidates WHERE inst_song_id={d}")
    assert d not in both()
    # Replaced row for row with the same totals: only the ids say so.
    _sql(models, "DELETE FROM mashup_candidates")
    _pair(models, b, a, 0.9)
    _pair(models, b, c, 0.7)
    assert both()[a]["as_vocal"] == 0


def test_the_models_matrix_is_what_coercing_each_value_gave():
    from matcher import model_scorer

    class Seen:
        def predict_proba(self, X):
            self.X = X
            return np.zeros((len(X), 2))
    names = ["a", "b", "c", "d"]
    for rows in ([{"a": 1, "b": None, "c": float("nan"), "d": True},
                  {"a": float("inf"), "b": np.float32(0.25), "c": -float("inf")}],
                 [{"a": "0.5", "b": "x", "c": [1], "d": 2}]):
        est = Seen()
        model_scorer.model_score_batch(rows, {"feature_names": names, "estimator": est})
        want = [[model_scorer._coerce(r.get(n)) for n in names] for r in rows]
        assert est.X.tolist() == want
