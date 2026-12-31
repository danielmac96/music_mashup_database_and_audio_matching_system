"""Studio lays both songs whole: the suggested part is a highlight over them,
not a cut. The functions that decide it run under Node; the rest is read from
the JSX (there is no JS test runner, readme §8)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from test_overlay_frontend import run_node  # noqa: E402

SRC = ROOT / "frontend" / "src"
STUDIO = (SRC / "components" / "MixStudio.jsx").read_text(encoding="utf-8")
PANEL = (SRC / "components" / "StudioPanel.jsx").read_text(encoding="utf-8")

OPT = {"vocal_section_start": 60.0, "vocal_section_end": 90.0,
       "inst_section_start": 40.0, "inst_section_end": 72.0,
       "alignment_offset": 0.25, "vocal_play_start": 59.5, "bed_play_start": 39.0,
       "vocal_play_end": 75.5, "bed_play_end": 55.8}


@pytest.fixture(scope="module")
def laid(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("whole")
    entry = tmp / "entry.js"
    entry.write_text(
        "export { placementFor, wholeSong, partOf, cutTo, mixdownClip } from "
        f'{json.dumps(str(SRC / "components" / "MixStudio.jsx"))};\n', encoding="utf-8")
    return run_node(tmp, entry, """
      const p = M.placementFor(D.opt, 1, 1.05);
      const v = { songId: 1, stem: "vocals", rate: 1, gain: 1, semitones: 0, rawDur: 200, ...M.wholeSong(p.vocal) };
      const b = { songId: 2, stem: "instrumental", rate: 1.05, gain: 1, semitones: 0, rawDur: 210, ...M.wholeSong(p.bed) };
      const slid = { ...b, offsetSec: b.offsetSec - 8 };
      const mine = { ...v, clipStart: 10, clipEnd: 70 };
      console.log(JSON.stringify({ p, v, b,
        vp: M.partOf(v, p.loop), bp: M.partOf(b, p.loop), sp: M.partOf(slid, p.loop),
        none: M.partOf(v, { start: 900, end: 910 }), cut: M.cutTo(v, p.loop),
        mine: M.cutTo(mine, p.loop), whole: M.mixdownClip(v), clip: M.mixdownClip(M.cutTo(v, p.loop)) }));
    """, {"opt": OPT})


def test_both_songs_are_laid_whole_at_the_scored_offset(laid):
    for side, lane in (("vocal", laid["v"]), ("bed", laid["b"])):
        assert lane["clipStart"] == 0 and lane["clipEnd"] is None
        assert lane["offsetSec"] == laid["p"][side]["offsetSec"]


def test_the_highlight_covers_the_same_audio_the_trim_used_to(laid):
    """The part under the highlight is the pair's play span on the vocal, and
    the bed's own span wherever both sound."""
    assert laid["vp"]["start"] >= OPT["vocal_play_start"] - 1e-6
    assert laid["vp"]["end"] <= OPT["vocal_play_end"] + 1e-6
    assert laid["bp"]["start"] >= OPT["bed_play_start"] - 1e-6
    assert laid["bp"]["end"] <= OPT["bed_play_end"] + 1e-6
    v = (laid["vp"]["end"] - laid["vp"]["start"])
    b = (laid["bp"]["end"] - laid["bp"]["start"]) / 1.05
    assert v == pytest.approx(b) and v > 14


def test_sliding_a_song_moves_what_is_under_the_highlight(laid):
    assert laid["sp"]["start"] - laid["bp"]["start"] == pytest.approx(8 * 1.05)
    assert laid["none"] is None


def test_a_cut_takes_the_highlight_but_never_a_trim_made_by_hand(laid):
    assert (laid["cut"]["clipStart"], laid["cut"]["clipEnd"]) == \
        pytest.approx((laid["vp"]["start"], laid["vp"]["end"]))
    assert (laid["mine"]["clipStart"], laid["mine"]["clipEnd"]) == (10, 70)
    assert "clip_start" not in laid["whole"]
    assert laid["clip"]["clip_start"] == pytest.approx(laid["vp"]["start"])


def test_opening_a_pair_a_pill_and_a_layer_never_trim():
    assert STUDIO.count("wholeSong(place") == 5
    layer = STUDIO[STUDIO.index("const addLayer ="):STUDIO.index("// ── undo / redo")]
    assert "clipStart" not in layer and "clipEnd" not in layer
    assert "outside the highlighted part" in layer


def test_appending_cuts_what_is_laid_to_its_highlight_first():
    fn = STUDIO[STUDIO.index("const layPairs ="):]
    fn = fn[:fn.index("// Several pairs share")]
    assert "cutTo(l, loop)" in fn and "setLanes(laid)" in fn


def test_looping_goes_off_without_losing_the_highlight():
    assert "setLoop(loopOn ? loop : null)" in STUDIO
    toggle = STUDIO[STUDIO.index("const toggleLoop = ()"):]
    assert "setLoopOn((on) => !on)" in toggle[:toggle.index("};")]
    assert "toggleLoop();" in STUDIO[STUDIO.index('e.key === "l"'):][:120]
    assert "loop, loopOn, loopBars" in STUDIO, "kept with the project"


def test_the_highlight_is_drawn_and_has_two_edges():
    css = (SRC / "styles.css").read_text(encoding="utf-8")
    block = css[css.index(".studio-part {"):]
    assert "pointer-events: none" in block[:block.index("}")], "a clip under it still drags"
    assert STUDIO.count("handlePartDown(e, ") == 2
    assert "whole song" in PANEL and "onWhole(lane)" in PANEL
