"""Rating a finished mashup in Studio (readme §5.14): the star is an ordinary
judgement, and how the mashup was set up is saved beside it, collected only."""
import importlib
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
SRC = ROOT / "frontend" / "src"
STUDIO = (SRC / "components" / "MixStudio.jsx").read_text(encoding="utf-8")


def _lane(role, song, **over):
    s = {"rate": 1.0, "semitones": 0, "offset_sec": 0.0, "start_sec": 30.0, "end_sec": 60.0,
         "gain": 0.8, "eq_low": 0, "eq_mid": 0, "eq_high": 0, "duck_db": 0,
         "hp_hz": 0, "lp_hz": 0, "fade_in": 0, "fade_out": 0}
    return {"role": role, "song_id": song, "stem": "vocals" if role == "vocal" else "instrumental",
            "bpm": 124.0, "muted": False, "suggested": dict(s), "final": {**s, **over}}


def _mix(**over):
    return {"project_bpm": 124.0, "crossfade": 0.5,
            "suggested_sections": {"vocal": 0, "bed": 1},
            "timing": {"vocal_sec": 30.0, "bed_sec_suggested": 40.0, "bed_sec": 42.0,
                       "shift_sec": 2.0, "shift_beats": 4.13},
            "lanes": [_lane("vocal", 1), _lane("bed", 2, gain=0.6, eq_low=-6.0, semitones=1)], **over}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("MASHUP_DATA_DIR", str(tmp_path))
    import config
    importlib.reload(config)
    import database.models as m
    importlib.reload(m)
    m.init_db()
    import api.routes.mashups as mashups
    importlib.reload(mashups)
    a = m.upsert_song("V", "a", "https://x/1")
    b = m.upsert_song("B", "b", "https://x/2")
    assert (a, b) == (1, 2)
    api = FastAPI()
    api.include_router(mashups.router, prefix="/api/mashups")
    return TestClient(api), m


def _rate(client, stars=5, vs=0, bs=1, **extra):
    return client.post("/api/mashups/feedback", json={
        "vocal_song_id": 1, "inst_song_id": 2, "rating": stars,
        "vocal_section": vs, "inst_section": bs, **extra})


def _rows(m, **kw):
    return m.get_studio_ratings(**kw)


# ── storage ──

def test_a_rating_saves_every_lane_suggested_and_final(app):
    client, m = app
    r = _rate(client, mix=_mix())
    assert r.status_code == 200 and r.json()["mix_saved"] is True
    [row] = _rows(m)
    assert (row["vocal_song_id"], row["inst_song_id"], row["vocal_section"],
            row["inst_section"], row["rating"]) == (1, 2, 0, 1, 5)
    mix = row["mix"]
    assert mix["v"] == 1 and mix["timing"]["shift_beats"] == 4.13
    bed = next(l for l in mix["lanes"] if l["role"] == "bed")
    assert set(bed["final"]) == set(bed["suggested"]) == set(m.STUDIO_LANE_SETTINGS)
    assert (bed["suggested"]["gain"], bed["final"]["gain"]) == (0.8, 0.6)
    assert (bed["final"]["eq_low"], bed["final"]["semitones"]) == (-6.0, 1.0)
    # ...and the star is the same judgement the pair list writes.
    [fb] = client.get("/api/mashups/feedback").json()["feedback"]
    assert (fb["rating"], fb["verdict"]) == (5, "love")


def test_rating_again_adds_a_row_and_leaves_one_judgement(app):
    client, m = app
    _rate(client, 3, mix=_mix())
    _rate(client, 5, mix=_mix(project_bpm=126.0))
    assert [(r["rating"], r["mix"]["project_bpm"]) for r in _rows(m)] == [(3, 124.0), (5, 126.0)]
    assert len(client.get("/api/mashups/feedback").json()["feedback"]) == 1


@pytest.mark.parametrize("bad", [{}, {"lanes": []}, {"lanes": "x"}, {"lanes": [{"song_id": "1"}]}])
def test_a_malformed_mix_never_costs_the_rating(app, bad):
    client, m = app
    r = _rate(client, 4, mix=bad)
    assert r.status_code == 200 and r.json()["mix_saved"] is False
    assert _rows(m) == []
    assert client.get("/api/mashups/feedback").json()["feedback"][0]["rating"] == 4


def test_unmeasured_is_null_and_unknown_fields_are_dropped(app):
    _, m = app
    mix = _mix(extra="x")
    mix["lanes"][0]["suggested"] = None
    mix["lanes"][1]["final"].update(gain=float("nan"), rate="fast", other=3)
    out = m.clean_studio_mix(mix)
    assert "extra" not in out and out["lanes"][0]["suggested"] is None
    final = out["lanes"][1]["final"]
    assert final["gain"] is None and final["rate"] is None and "other" not in final


def test_a_rating_without_a_mix_writes_no_settings(app):
    client, m = app
    assert _rate(client).json()["mix_saved"] is False
    client.post("/api/mashups/feedback", json={"vocal_song_id": 1, "inst_song_id": 2,
                                               "verdict": "ok", "mix": _mix()})
    assert _rows(m) == []


def test_clearing_marks_only_that_pairings_settings_and_deletes_none(app):
    client, m = app
    _rate(client, mix=_mix())
    _rate(client, vs=2, mix=_mix())
    client.request("DELETE", "/api/mashups/feedback", json={
        "vocal_song_id": 1, "inst_song_id": 2, "vocal_section": 0, "inst_section": 1})
    assert [r["vocal_section"] for r in _rows(m)] == [2]
    assert len(_rows(m, include_cleared=True)) == 2


def _sec(start, end):
    return {"start_sec": start, "end_sec": end, "label": "verse", "confidence": 1.0,
            "energy": 0.5, "bar_count": 8}


def test_a_recut_carries_the_settings_with_the_judgement(app):
    client, m = app
    m.replace_sections(1, [_sec(0, 30), _sec(30, 60)])
    _rate(client, vs=1, mix=_mix())
    _rate(client, vs=0, mix=_mix())
    # 30-60 becomes section 2; 0-30 is halved, so nothing holds most of it.
    m.replace_sections(1, [_sec(0, 15), _sec(15, 30), _sec(30, 60)])
    rows = _rows(m)
    fb = {f["id"]: f for f in m.get_pair_feedback()}
    assert rows[0]["vocal_section"] == 2 and rows[0]["sections_stale"] == 0
    assert rows[1]["sections_stale"] == 1
    assert sorted(f["vocal_section"] for f in fb.values()) == \
        sorted(r["vocal_section"] for r in rows)


def test_the_migration_adds_a_table_and_touches_nothing_else(tmp_path):
    from database import schema
    conn = sqlite3.connect(tmp_path / "m.db")
    schema.apply(conn)
    conn.execute("DROP TABLE studio_ratings")
    q = "SELECT name, sql FROM sqlite_master ORDER BY name"
    before = conn.execute(q).fetchall()
    schema._studio_ratings(conn)
    schema._studio_ratings(conn)                             # idempotent
    after = conn.execute(q).fetchall()
    assert [r for r in after if "studio_ratings" not in r[0]] == before
    conn.close()


def test_only_training_reads_the_settings():
    """They teach (matcher/corrections.py, readme §5.8); no rule score, order or
    worker reads them, and their one reader never writes. Studio's reopen
    (`/as-rated`, §5.14) reads them through that same module."""
    readers = []
    for path in [*(ROOT / "matcher").glob("*.py"), *(ROOT / "api" / "workers").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        if "FROM studio_ratings" in text or "mix_json" in text:
            readers.append(path.name)
        if path.name != "learning.py":
            assert "import corrections" not in text, path.name
    assert readers == ["corrections.py"]
    source = (ROOT / "matcher" / "corrections.py").read_text(encoding="utf-8")
    assert not [w for w in ("INSERT", "UPDATE", "DELETE", "commit(") if w in source]
    routes = [p.name for p in (ROOT / "api" / "routes").glob("*.py")
              if "matcher.corrections" in p.read_text(encoding="utf-8")
              or "FROM studio_ratings" in p.read_text(encoding="utf-8")]
    assert routes == ["mashups.py"]


# ── opening a corrected pair the way it was rated (§5.14) ──

def _as_rated(client, vs=0, bs=1):
    q = {"vocal_song_id": 1, "inst_song_id": 2}
    if vs is not None:
        q.update(vocal_section=vs, inst_section=bs)
    r = client.get("/api/mashups/as-rated", params=q)
    assert r.status_code == 200
    return r.json()["as_rated"]


def _as_suggested():
    mix = _mix(timing={"vocal_sec": 30.0, "bed_sec_suggested": 40.0, "bed_sec": 40.0,
                       "shift_sec": 0.0, "shift_beats": 0.0})
    mix["lanes"][1]["final"]["semitones"] = 0
    return mix


def test_a_corrected_pair_answers_with_the_settings_it_was_rated_at(app):
    client, _ = app
    assert _as_rated(client) is None                       # nothing rated yet
    _rate(client, 4, mix=_mix())
    got = _as_rated(client)
    assert got["changed"] == ["key", "bar"] and got["rating"] == 4
    assert (got["vocal_section"], got["inst_section"]) == (0, 1)
    assert got["suggested_sections"] == {"vocal": 0, "bed": 1}
    assert (got["vocal_semitones"], got["bed_semitones"]) == (0, 1)
    assert (got["vocal_sec"], got["bed_sec"]) == (30.0, 42.0)
    assert (got["vocal_start_sec"], got["vocal_end_sec"]) == (30.0, 60.0)
    # The song pair with no sections named: its newest correction.
    assert _as_rated(client, vs=None)["bed_sec"] == 42.0
    # Another pairing of the same songs opens as suggested.
    assert _as_rated(client, 3, 4) is None


def test_a_pair_rated_as_suggested_opens_as_suggested(app):
    client, _ = app
    _rate(client, 5, mix=_as_suggested())
    assert _as_rated(client) is None
    # The newest star stands: rated as changed, then again as suggested.
    _rate(client, 5, mix=_mix())
    _rate(client, 5, mix=_as_suggested())
    assert _as_rated(client) is None


def test_another_section_opens_from_the_suggested_pairing_too(app):
    client, _ = app
    _rate(client, 5, vs=0, bs=2, mix=_mix())                # the bed slid to section 2
    for opened in ((0, 1), (0, 2)):
        got = _as_rated(client, *opened)
        assert "section" in got["changed"] and got["inst_section"] == 2, opened


def test_a_suggestion_rated_as_suggested_since_opens_as_suggested(app):
    client, _ = app
    _rate(client, 5, vs=0, bs=2, mix=_mix())                # moved off (0, 1) to (0, 2)
    assert _as_rated(client, 0, 1)["inst_section"] == 2
    _rate(client, 3, mix=_as_suggested())                   # then (0, 1) as it came
    assert _as_rated(client, 0, 1) is None
    # The pairing you moved to still opens the way you rated it.
    assert _as_rated(client, 0, 2)["inst_section"] == 2


def test_a_suggestion_rated_in_the_pair_list_since_opens_as_suggested(app):
    client, m = app
    _rate(client, 5, vs=0, bs=2, mix=_mix())
    conn = m.get_conn(m.DB_PATH)
    for table in ("studio_ratings", "pair_feedback"):          # rated a minute ago
        conn.execute(f"UPDATE {table} SET created_at = datetime('now', '-1 minute')")
    conn.commit()
    conn.close()
    assert _as_rated(client, 0, 1)["inst_section"] == 2
    _rate(client, 2)                                        # the suggestion, in the pair list
    assert _as_rated(client, 0, 1) is None
    assert _as_rated(client, 0, 2)["inst_section"] == 2


def test_a_cleared_or_later_rating_opens_as_suggested(app):
    client, _ = app
    _rate(client, 5, mix=_mix())
    _rate(client, 2)                                        # re-rated in the pair list
    assert _as_rated(client) is None
    _rate(client, 4, mix=_mix())
    assert _as_rated(client)["rating"] == 4
    client.request("DELETE", "/api/mashups/feedback", json={
        "vocal_song_id": 1, "inst_song_id": 2, "vocal_section": 0, "inst_section": 1})
    assert _as_rated(client) is None


# ── the Studio side, run under Node ──

def _node(tmp_path, body):
    node = shutil.which("node")
    if not node:
        pytest.skip("needs Node")
    mod = tmp_path / "studioMix.mjs"
    mod.write_text((SRC / "studioMix.js").read_text(encoding="utf-8"), encoding="utf-8")
    run = tmp_path / "run.mjs"
    run.write_text(f"import * as M from {json.dumps(mod.as_uri())};\n{body}", encoding="utf-8")
    out = subprocess.run([node, str(run)], check=True, capture_output=True, text=True,
                         encoding="utf-8")
    return json.loads(out.stdout)


SETUP = """
const trimOf = (l) => ({ cs: 0, ce: l.dur });
const vocal = { id: 1, songId: 11, stem: 'vocals', offsetSec: 0, rate: 1, semitones: 0, gain: 0.85, bpm: 120, dur: 200 };
const bed = { id: 2, songId: 22, stem: 'instrumental', offsetSec: -20, rate: 1, semitones: 2, gain: 0.8, bpm: 120, dur: 200 };
const range = { start: 40, end: 56 };
const place = { vocal: { offsetSec: 0, clipStart: 40, clipEnd: 56 }, bed: { offsetSec: -20, clipStart: 60, clipEnd: 76 }, loop: range };
const suggest = (l) => (l.id === 1 ? { rate: 1, semitones: 0, gain: 0.85, hpHz: 0 } : { rate: 1, semitones: 2, gain: 0.8, hpHz: 120 });
const save = (over = {}, r = range) => M.mixSettings({ lanes: [vocal, { ...bed, ...over }], vocal,
  bed: { ...bed, ...over }, trimOf, range: r, place, suggest, projectBpm: 120, cross: 0.5,
  armed: { vocal_section_idx: 1000, inst_section_idx: 1003 } });
"""


def test_an_untouched_mix_saves_final_equal_to_suggested(tmp_path):
    mix = _node(tmp_path, SETUP + "console.log(JSON.stringify(save()));")
    assert mix["timing"] == {"vocal_sec": 40, "bed_sec": 60, "bed_sec_suggested": 60,
                             "shift_sec": 0, "shift_beats": 0}
    for lane in mix["lanes"]:
        for k in ("rate", "semitones", "offset_sec", "start_sec", "end_sec", "gain"):
            assert lane["suggested"][k] == lane["final"][k], (lane["role"], k)
    assert mix["suggested_sections"] == {"vocal": 1000, "bed": 1003}


def test_a_nudge_and_a_bar_read_apart(tmp_path):
    nudge, bar = _node(tmp_path, SETUP + """
      console.log(JSON.stringify([save({ offsetSec: -20.01 }), save({ offsetSec: -22 })]));""")
    assert nudge["timing"]["shift_sec"] == pytest.approx(0.01)
    assert bar["timing"]["shift_beats"] == pytest.approx(4)
    assert bar["lanes"][1]["final"]["start_sec"] == 62
    assert bar["lanes"][1]["suggested"]["start_sec"] == 60


def test_the_browsers_names_are_the_servers(tmp_path, app):
    _, m = app
    mix = _node(tmp_path, SETUP + "console.log(JSON.stringify(save()));")
    for lane in mix["lanes"]:
        assert set(lane["final"]) == set(lane["suggested"]) == set(m.STUDIO_LANE_SETTINGS)
    assert set(mix["timing"]) == set(m.STUDIO_TIMING)
    clean = m.clean_studio_mix(mix)
    assert {k: clean[k] for k in mix} == mix


def test_the_rating_goes_to_the_section_that_is_heard(tmp_path):
    out = _node(tmp_path, SETUP + """
      const secs = [{ section_index: 1000, start_sec: 40, end_sec: 56 },
                    { section_index: 1001, start_sec: 56, end_sec: 90 }];
      const heard = (off) => M.heardOf({ ...vocal, offsetSec: off }, { cs: 0, ce: 200 }, range);
      console.log(JSON.stringify([
        M.sectionHeard(secs, heard(0), 1000), M.sectionHeard(secs, heard(-3), 1000),
        M.sectionHeard(secs, heard(-16), 1000), M.sectionHeard(secs, heard(-8), 1000),
        M.sectionHeard(secs, heard(-8), 1001), M.sectionHeard([], heard(0), 1000),
        M.sectionHeard(secs, null, 1000)]));""")
    assert out == [1000, 1000, 1001, 1000, 1001, 1000, 1000]


def test_a_mashup_built_by_hand_can_be_rated(tmp_path):
    pair, none, mix = _node(tmp_path, SETUP + """
      const p = M.handBuiltPair([vocal, bed], trimOf, range);
      console.log(JSON.stringify([[p.vocal.songId, p.bed.songId], M.handBuiltPair([vocal, bed], trimOf, null),
        M.mixSettings({ lanes: [vocal, bed], ...p, trimOf, range })]));""")
    assert pair == [11, 22] and none is None
    assert all(l["suggested"] is None for l in mix["lanes"])
    assert mix["timing"]["shift_sec"] is None and mix["timing"]["bed_sec"] == 60


def test_a_rated_pair_is_laid_where_it_was_heard(tmp_path):
    out = _node(tmp_path, """
      const rated = { vocal_sec: 30, bed_sec: 42, vocal_semitones: 0, bed_semitones: 1.2,
                      vocal_start_sec: 30, vocal_end_sec: 60 };
      const v = { offsetSec: 20, rate: 1 }, b = { offsetSec: 0, rate: 1 };
      const loop = { start: 10, end: 20 };
      console.log(JSON.stringify([
        M.asRatedPlacement(rated, v, b, loop, 200),
        M.asRatedPlacement({ ...rated, vocal_sec: 2, bed_sec: 40 }, v, b, loop, 200),
        M.asRatedPlacement({ ...rated, vocal_start_sec: 0, vocal_end_sec: 200 }, v, b, loop, 200),
        M.asRatedPlacement({ ...rated, vocal_sec: null }, v, { offsetSec: 0, rate: 2 }, null, 200),
        M.asRatedPlacement(null, v, b, loop),
        [M.ratedChanges(["key"]), M.ratedChanges(["key", "bar"]),
         M.ratedChanges(["key", "bar", "section"]), M.ratedChanges([])]]));""")
    same, lead, whole, unplaced, none, words = out
    # The bed second heard under vocal second 30 meets it again; keys rounded.
    assert same["vocal"] == {"offsetSec": 20, "semitones": 0}
    assert same["bed"] == {"offsetSec": 20 + 30 - 42, "semitones": 1}
    assert same["loop"] == {"start": 50, "end": 80}
    # Nothing hangs off the front of the timeline: both move, the loop too.
    assert lead["bed"]["offsetSec"] == 0 and lead["vocal"]["offsetSec"] == 38
    assert lead["loop"] == {"start": 68, "end": 98}
    # A whole song heard was no loop: the suggestion's stays.
    assert whole["loop"] == {"start": 10, "end": 20}
    assert unplaced["bed"]["offsetSec"] == 0 and unplaced["loop"] == {"start": 50, "end": 80}
    assert none is None
    assert words == ["key", "key and bar", "key, bar and section", ""]


def test_studio_opens_a_corrected_pair_as_rated_with_a_way_back():
    api_js = (SRC / "api.js").read_text(encoding="utf-8")
    assert "/api/mashups/as-rated?" in api_js
    assert "api.getAsRated(vTrack.id, bTrack.id, seeded.vocal_section_idx" in STUDIO
    assert "asRatedPlacement(rated, v, b, place.loop" in STUDIO
    # One way back, the panel's own: the toast's button runs ↺ all to suggestion.
    assert 'label: "Back to the suggestion", onClick: () => resetAllRef.current?.()' in STUDIO
    assert "resetAllRef.current = resetAll;" in STUDIO
    assert "asRated={asRatedNow}" in STUDIO
    panel = (SRC / "components" / "StudioPanel.jsx").read_text(encoding="utf-8")
    assert "as you rated it" in panel and "↺ all to suggestion" in panel
    # A landing just chosen in the overlay is opened where it was chosen.
    assert "seeded && !seed.landingMoved" in STUDIO
    assert "landingMoved: Boolean(c.landing_moved)" in (SRC / "App.jsx").read_text(encoding="utf-8")
    overlay = (SRC / "components" / "overlay" / "OverlayPanel.jsx").read_text(encoding="utf-8")
    assert "landing_moved: offset !== (payload?.current ?? 0) || phrase !== 0" in overlay


def test_studio_has_one_rating_control():
    assert "verdict-btn" not in STUDIO and "judgeOption" not in STUDIO
    assert "VERDICT_MARK" in STUDIO                      # the pills still show the outcome
    assert "api.clearPairFeedback(ids)" in STUDIO
    panel = (SRC / "components" / "StudioPanel.jsx").read_text(encoding="utf-8")
    assert "Rate this mashup" in panel
    assert "onRated={ratings.refresh}" in (SRC / "App.jsx").read_text(encoding="utf-8")
