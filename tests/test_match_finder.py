"""Find a match (GET /api/mashups/suggest): a genre, a tempo and an energy in,
mashups to try out — from the scored pairs, in the dock's order, never a pair
already judged, and close ones labelled as close."""
import json
import re
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

SRC = ROOT / "frontend" / "src"

# (genre as uploaded, style the analysis heard, bpm, energy)
SONGS = [
    ("House", "Electronic---House", 126.0, 0.9),           # 0
    ("#housemusic", "Electronic---Deep House", 125.0, 0.8),  # 1
    ("Trap", "Hip Hop---Trap", 70.0, 0.5),                 # 2
    ("Dubstep", "Electronic---Dubstep", 140.0, 0.7),       # 3
    ("Rap", None, 92.0, 0.2),                              # 4
    ("Drum & Bass", "Electronic---Drum n Bass", 174.0, 0.6),  # 5
]
# (vocal, bed, score, bed section, scorer)
PAIRS = [
    (0, 1, 0.90, "drop", "heuristic"),
    (1, 0, 0.80, "breakdown", "heuristic"),
    (2, 3, 0.70, "drop", "heuristic"),
    (4, 2, 0.60, "drop", "heuristic"),
    (5, 4, 0.50, "drop", "heuristic"),
    (0, 3, 0.95, "drop", "provisional"),
]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "m.db"))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    monkeypatch.setenv("MASHUP_DATA_DIR", str(tmp_path / "data"))
    import config
    importlib.reload(config)
    import database.models as models
    importlib.reload(models)
    import api.routes.mashups as mashups
    importlib.reload(mashups)
    models.init_db(models.DB_PATH)
    ids = []
    for n, (genre, style, bpm, energy) in enumerate(SONGS):
        sid = models.upsert_song(f"S{n}", f"A{n}", f"https://sc/{n}", 200, genre,
                                 status="analysed")
        ids.append(sid)
        conn = models.get_conn(models.DB_PATH)
        conn.execute("INSERT INTO features (song_id, stem_type, bpm, tags_json) VALUES (?,?,?,?)",
                     (sid, "full", bpm,
                      json.dumps({"genre": [{"label": style, "p": 0.6}]}) if style else None))
        conn.commit()
        conn.close()

    def side(i):
        return {"song_id": ids[i], "title": f"S{i}", "artist": "A", "bpm": SONGS[i][2],
                "camelot": "8A", "loudness_rms": 0.1, "energy": SONGS[i][3]}
    models.bulk_upsert_candidates([
        models.candidate_row(
            side(v), side(b), {"total": score, "bpm_score": 1.0, "key_score": 1.0,
                               "energy_score": 0.5, "timbre_score": 0.5},
            scorer=scorer,
            section_pair={"vocal_section_idx": 1, "inst_section_idx": 2,
                          "vocal_section_label": "chorus", "inst_section_label": label})
        for v, b, score, label, scorer in PAIRS])
    app = FastAPI()
    app.include_router(mashups.router, prefix="/api/mashups")
    client = TestClient(app)

    def ask(**params):
        r = client.get("/api/mashups/suggest", params=params)
        assert r.status_code == 200, r.text
        body = r.json()
        return body, [(ids.index(c["vocal_song_id"]), ids.index(c["inst_song_id"]), c["near"])
                      for c in body["candidates"]]
    return client, models, ids, ask


def test_an_open_brief_lists_every_pair_that_can_be_heard_best_first(env):
    _, _, _, ask = env
    body, rows = ask()
    # The provisional pair scores highest and has no stems to play.
    assert rows == [(0, 1, None), (1, 0, None), (2, 3, None), (4, 2, None), (5, 4, None)]
    assert body["exact"] == 5
    # The cards' own fields came along.
    assert {"recipe", "confidence_tier", "semitone_shift", "dropin"} <= set(body["candidates"][0])


def test_genre_reads_the_upload_and_the_heard_style_by_whole_words(env):
    _, _, _, ask = env
    assert ask(genre="house")[1] == [(0, 1, None), (1, 0, None)]
    assert ask(genre="Deep House")[1] == [(0, 1, None), (1, 0, None)]
    assert ask(genre="Rap")[1] == [(4, 2, None), (5, 4, None)]       # never "Trap"
    assert ask(genre="Drum n Bass")[1] == [(5, 4, None)]             # = "Drum & Bass"
    assert ask(genre="Polka")[1] == []


def test_tempo_is_the_one_the_mashup_is_felt_at(env):
    _, _, _, ask = env
    # A 70 BPM vocal over a 140 BPM bed answers to both; a 174 vocal over a 92
    # bed (doubled) to 174 and not to 87.
    for bpm in (70, 140):
        assert (2, 3, None) in ask(bpm=bpm)[1], bpm
    assert (5, 4, None) in ask(bpm=174)[1]
    assert (5, 4, None) not in ask(bpm=126)[1]


def test_felt_tempo_agrees_with_the_scorers_fold(env):
    _, models, _, _ = env
    from matcher.match import effective_bpm
    conn = models.get_conn(models.DB_PATH)
    try:
        for v in (60, 70, 87, 100, 126, 140, 174):
            for b in range(60, 180, 7):
                got = conn.execute(
                    f"SELECT {models._FELT_BPM_SQL} FROM (SELECT ? AS vocal_bpm, ? AS inst_bpm) mc",
                    (float(v), float(b))).fetchone()[0]
                assert got == pytest.approx(v * b / effective_bpm(v, b)), (v, b)
    finally:
        conn.close()


def test_peak_time_leaves_calm_bed_sections_out(env):
    _, _, _, ask = env
    body, rows = ask(energy="high")
    exact = [r for r in rows if r[2] is None]
    # (1, 0) has the most energetic bed record but lands on its breakdown.
    assert (1, 0, None) not in exact and exact
    assert body["exact"] == len(exact)


def test_close_ones_follow_the_exact_and_say_what_they_miss(env):
    _, _, _, ask = env
    body, rows = ask(genre="Dubstep", bpm=132)
    assert body["exact"] == 0
    assert rows[0] == (2, 3, "tempo")                # 140 is within 12 of 132
    assert all(near == "genre" for _, _, near in rows[1:])
    assert {(v, b) for v, b, near in rows if near == "genre"} == set()  # none at 132 ± 5
    body, rows = ask(genre="Dubstep", bpm=126)
    assert [r for r in rows if r[2] == "genre"] == [(0, 1, "genre"), (1, 0, "genre")]
    assert len({r[:2] for r in rows}) == len(rows)
    # One thing asked: dropping it would suggest anything, so nothing is close.
    assert ask(genre="Polka")[1] == []


def test_a_judged_or_hidden_pair_is_not_suggested_again(env):
    client, models, ids, ask = env
    # Judged on OTHER sections of the same two songs: still not new.
    models.upsert_pair_feedback(ids[0], ids[1], "no", rating=1,
                                vocal_section=5, inst_section=6)
    client.post("/api/mashups/hidden", json={"vocal_song_id": ids[1], "inst_song_id": ids[0]})
    assert ask()[1] == [(2, 3, None), (4, 2, None), (5, 4, None)]


def test_a_bad_brief_is_refused(env):
    client, *_ = env
    assert client.get("/api/mashups/suggest?energy=loud").status_code == 400
    assert client.get("/api/mashups/suggest?bpm=5").status_code == 400


def test_options_count_what_each_genre_finds(env):
    client, *_ , ask = env
    o = client.get("/api/mashups/suggest/options").json()
    assert o["pairs"] == 5 and (o["bpm_min"], o["bpm_max"]) == (70.0, 174.0)
    songs = {g["genre"]: g["songs"] for g in o["genres"]}
    assert songs["House"] == 2 and songs["Deep House"] == 1
    assert songs["Rap"] == 1 and songs["Trap"] == 1
    assert len([g for g in songs if "Drum" in g]) == 1     # both spellings, one entry
    assert all(ask(genre=g)[0]["exact"] for g in songs)    # nothing offered finds nothing


def test_the_page_is_wired():
    app = (SRC / "App.jsx").read_text(encoding="utf-8")
    page = (SRC / "components" / "MatchFinder.jsx").read_text(encoding="utf-8")
    hook = (SRC / "hooks" / "useMatchFinder.js").read_text(encoding="utf-8")
    assert '["match", "Find a match"' in (SRC / "shell" / "Sidebar.jsx").read_text(encoding="utf-8")
    assert "<MatchFinder" in app and "useMatchFinder({" in app
    # The dock's card, the app's one player and ratings; no second of any.
    assert "<PairCard" in page and "player.toggle(" in page
    assert "usePlayer(" not in page + hook and "useRatings(" not in page + hook
    # Judgements and events say which screen they came from.
    assert 'ratings.rate(c, n, "match")' in page
    assert set(re.findall(r'context: "(\w+)"', page + hook)) == {"match"}
    # App leaves the space bar to the page while it is open.
    assert 'if (route === "match") return undefined;' in app
