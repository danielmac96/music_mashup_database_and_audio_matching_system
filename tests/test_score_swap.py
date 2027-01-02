"""The pair list stays up while it is being re-scored (readme §5.7, §7)."""
import importlib
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    from scripts import synth_library
    out = tmp_path_factory.mktemp("synth")
    synth_library.generate(out, 24, seed=5, planted=2)
    return out


@pytest.fixture()
def lib(library, tmp_path, monkeypatch):
    """A scored copy of one small synthetic library."""
    src, dst = sqlite3.connect(library / "mashup.db"), sqlite3.connect(tmp_path / "mashup.db")
    src.backup(dst)
    src.close()
    dst.close()
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "mashup.db"))
    monkeypatch.setenv("MASHUP_DATA_DIR", str(library))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(library / "audio"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path / "settings"))
    import config
    importlib.reload(config)
    from database import models
    importlib.reload(models)
    from matcher import match
    importlib.reload(match)
    match.score_all_pairs()
    return models, match


def _pairs(models):
    conn = models.get_conn()
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT combo_type, vocal_song_id, inst_song_id, vocal_section_idx, "
            "inst_section_idx, score_total, scorer FROM mashup_candidates ORDER BY id")]
    finally:
        conn.close()


def _shape(models):
    from database import schema
    conn = models.get_conn()
    try:
        return schema.shape(conn)
    finally:
        conn.close()


@pytest.mark.parametrize("song_ids", [None, [1]])
def test_the_old_pairs_are_listed_until_the_new_ones_replace_them(lib, song_ids):
    models, match = lib
    before, seen = _pairs(models), []
    assert before
    match.score_all_pairs(song_ids=song_ids, progress=lambda *_: seen.append(len(_pairs(models))))
    assert seen and min(seen) >= len(before)
    assert sorted(_pairs(models), key=repr) == sorted(before, key=repr)


@pytest.mark.parametrize("song_ids", [None, [1]])
def test_a_run_that_dies_leaves_the_pairs_it_found(lib, monkeypatch, song_ids):
    models, match = lib
    before = _pairs(models)

    def die(pct, _label=""):
        if pct >= 90:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        match.score_all_pairs(song_ids=song_ids, progress=die)
    assert _pairs(models) == before


def test_a_swap_that_fails_leaves_the_pairs_it_found(lib, monkeypatch):
    models, match = lib
    before, shape = _pairs(models), _shape(models)
    stage = models.stage_candidates
    # The same pairing twice: refused by the unique index, after the old table went.
    monkeypatch.setattr(models, "stage_candidates",
                        lambda rows, **kw: stage([*rows, rows[0]], **kw))
    with pytest.raises(sqlite3.IntegrityError):
        match.score_all_pairs()
    assert _pairs(models) == before and _shape(models) == shape


def test_the_swapped_table_has_the_same_shape_and_ids_never_come_back(lib):
    models, match = lib
    shape = _shape(models)
    top = models.newest_candidate_id()
    match.score_all_pairs()
    assert _shape(models) == shape
    conn = models.get_conn()
    assert conn.execute("SELECT MIN(id) FROM mashup_candidates").fetchone()[0] == top + 1
    conn.close()


def test_a_pair_forced_during_a_run_is_kept_and_an_older_one_is_not(lib):
    models, match = lib
    _, v, i, *_ = next(p for p in _pairs(models) if p[0] == "vocal_over_instrumental")
    conn = models.get_conn()
    row = dict(conn.execute("SELECT * FROM mashup_candidates WHERE vocal_song_id=? "
                            "AND inst_song_id=?", (v, i)).fetchone())
    conn.close()

    def force(section):
        r = {**row, "scorer": match.FORCED_SCORER, "vocal_section_idx": section}
        r.pop("id")
        c = models.get_conn()
        c.execute(f"INSERT INTO mashup_candidates ({','.join(r)}) "
                  f"VALUES ({','.join('?' * len(r))})", tuple(r.values()))
        c.commit()
        c.close()
    force(901)
    done = []
    match.score_all_pairs(progress=lambda *_: done or (done.append(1), force(902)))
    assert [p[3] for p in _pairs(models) if p[6] == match.FORCED_SCORER] == [902]


def test_a_star_lands_while_the_staged_rows_are_written(lib):
    """Nothing in a run holds the database between its first and last commit."""
    models, match = lib
    c = sqlite3.connect(models.DB_PATH, timeout=0)
    stars = []

    def star(*_):
        c.execute("INSERT INTO pair_feedback (vocal_song_id, inst_song_id, vocal_section, "
                  "inst_section, verdict, rating) VALUES (1, 2, ?, 0, 'love', 5)", (len(stars),))
        c.commit()
        stars.append(1)
    match.score_all_pairs(progress=star)
    assert c.execute("SELECT COUNT(*) FROM pair_feedback").fetchone()[0] == len(stars) > 0
    c.close()
