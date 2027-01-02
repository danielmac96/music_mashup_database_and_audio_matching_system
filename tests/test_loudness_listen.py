"""The blind listening test for the loudness term (scripts/loudness_listen.py):
its list must be the dock's own two orders, its arithmetic the scorer's, and
the library it reads must come out untouched."""
import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def listen():
    return _load("loudness_listen")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    out = tmp_path_factory.mktemp("listen") / "lib"
    _load("synth_library").generate(str(out), 40, 11, 4, force=True)
    db = out / "mashup.db"
    from matcher.match import score_all_pairs
    score_all_pairs(db_path=db)
    return db


def test_the_list_is_two_real_groups_and_the_library_is_untouched(listen, library, tmp_path):
    before = hashlib.sha256(library.read_bytes()).hexdigest()
    made = listen.build(library, tmp_path / "bench" / "l.json", want=5, seed=1)
    assert hashlib.sha256(library.read_bytes()).hexdigest() == before
    assert [p.name for p in (tmp_path / "bench").iterdir()] == ["l.json"]   # the copy is gone
    # Every stored total is the one this arithmetic gives: it is the scorer's.
    assert made["rows"] and made["explained"] == made["rows"]
    groups = [p["group"] for p in made["pairs"]]
    assert groups.count("enters") and groups.count("leaves")
    top = {listen._key(r) for r in listen._order(library, 3000)[:made["top"]]}
    for p in made["pairs"]:
        assert ((p["vocal"], p["bed"]) in top) == (p["group"] == "leaves")


def test_judged_pairs_are_left_out(listen):
    def rows(*ids):
        return [{"vocal_song_id": i, "inst_song_id": 100 + i} for i in ids]
    before, after = rows(1, 2, 3, 4), rows(5, 6, 1, 2, 3, 4)
    enter, leave, n = listen.changed(before[:2], after[:2], 2)
    assert [listen._key(r)[0] for r in enter] == [5, 6]
    assert [listen._key(r)[0] for r in leave] == [1, 2]
    enter, _, _ = listen.changed(before[:2], after[:2], 2, {(5, 105)})
    assert [listen._key(r)[0] for r in enter] == [6]


def test_only_ratings_given_since_the_list_count(listen, tmp_path):
    db = tmp_path / "r.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE pair_feedback (id INTEGER PRIMARY KEY, vocal_song_id,"
                     " inst_song_id, rating, verdict, created_at)")
        conn.executemany("INSERT INTO pair_feedback VALUES (?,?,?,?,?,?)", [
            (1, 1, 2, 1, "no", "2027-01-01 00:00:00"),      # before the list
            (2, 3, 4, 2, "no", "2027-01-03 00:00:00"),
            (3, 3, 4, 5, "love", "2027-01-04 00:00:00"),    # the newest stands
            (4, 5, 6, None, "love", "2027-01-04 00:00:00")])
    conn.close()
    made = json.loads(json.dumps({"made_at": "2027-01-02 00:00:00", "pairs": [
        {"group": "enters", "vocal": 1, "bed": 2},
        {"group": "enters", "vocal": 3, "bed": 4},
        {"group": "leaves", "vocal": 5, "bed": 6}]}))
    assert listen.ratings(db, made) == {"enters": [5], "leaves": [5]}


def test_the_verdict_needs_enough_ratings_and_a_gap_that_is_not_luck(listen):
    assert "Too few" in listen.verdict({"enters": [5] * 9, "leaves": [1] * 20})
    assert "drop the loudness match" in listen.verdict({"enters": [5] * 12, "leaves": [2] * 12})
    assert "keep the loudness match" in listen.verdict({"enters": [2] * 12, "leaves": [5] * 12})
    assert "No clear winner" in listen.verdict({"enters": [3, 4] * 6, "leaves": [4, 3] * 6})
