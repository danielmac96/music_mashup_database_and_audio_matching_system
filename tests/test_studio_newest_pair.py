"""The newest pair takes Studio over, and nothing worked on is lost to it: an
edited arrangement goes to Snapshots first. The rules run under Node."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from test_overlay_frontend import run_node  # noqa: E402

SRC = ROOT / "frontend" / "src"
STUDIO = (SRC / "components" / "MixStudio.jsx").read_text(encoding="utf-8")
APP = (SRC / "App.jsx").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def rules(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("snaps")
    entry = tmp / "entry.js"
    entry.write_text("export { arrangementSig, worthKeeping, trimSnapshots } from "
                     f'{json.dumps(str(SRC / "components" / "MixStudio.jsx"))};\n', encoding="utf-8")
    return run_node(tmp, entry, """
      const lane = (songId, stem, more = {}) => ({ songId, stem, offsetSec: 3.2, rate: 1.02, gain: 0.8, ...more });
      const base = { projectBpm: 124, loop: { start: 1, end: 9 }, lanes: [lane(1, "vocals"), lane(2, "instrumental")] };
      const pair = { ...base, pairCtx: { opened: M.arrangementSig(base) } };
      const edit = (k, v) => ({ ...pair, lanes: [pair.lanes[0], { ...pair.lanes[1], [k]: v }] });
      const kinds = { offsetSec: 3.25, rate: 1.03, semitones: 1, gain: 0.7, eqLow: -3, duckDb: 6, fadeIn: 1, hpHz: 120, clipEnd: 40, muted: true };
      const auto = Array.from({ length: 14 }, (_, i) => ({ at: i, auto: true }));
      const mine = Array.from({ length: 20 }, (_, i) => ({ at: 100 + i }));
      const kept = M.trimSnapshots([...auto, ...mine]);
      console.log(JSON.stringify({
        empty: M.worthKeeping({ lanes: [] }), none: M.worthKeeping(null),
        untouched: M.worthKeeping(pair), noise: M.worthKeeping(edit("offsetSec", 3.2000001)),
        edits: Object.fromEntries(Object.entries(kinds).map(([k, v]) => [k, M.worthKeeping(edit(k, v))])),
        tempo: M.worthKeeping({ ...pair, projectBpm: 126 }),
        loop: M.worthKeeping({ ...pair, loop: { start: 1, end: 5 } }),
        layered: M.worthKeeping({ ...pair, lanes: [...pair.lanes, lane(3, "vocals")] }),
        byHand: M.worthKeeping(base), saved: M.worthKeeping(edit("gain", 0.7), [edit("gain", 0.7)]),
        autos: kept.filter((s) => s.auto).map((s) => s.at), mine: kept.filter((s) => !s.auto).length }));
    """, {})


def test_browsing_pairs_leaves_no_snapshots_behind(rules):
    assert not any(rules[k] for k in ("empty", "none", "untouched", "noise", "saved"))


def test_any_edit_is_worth_keeping(rules):
    assert all(rules["edits"].values()), rules["edits"]
    assert rules["tempo"] and rules["loop"] and rules["layered"] and rules["byHand"]


def test_automatic_snapshots_never_push_out_your_own(rules):
    assert rules["mine"] == 20
    assert rules["autos"] == list(range(10)), "the newest ten"


def test_the_last_project_is_kept_before_the_new_pair_is_laid():
    seed = STUDIO[STUDIO.index('const token = `${seed.vocalId ?? ""}'):]
    assert seed.index("keepPrevious();") < seed.index("setLanes([]);")
    # Arriving with a pair must not switch saving on: the empty timeline would
    # overwrite the stored project before it is kept.
    mount = STUDIO[STUDIO.index("const s = seedAtMount.current;"):][:400]
    assert "s?.instId != null) return;" in mount
    keep = STUDIO[STUDIO.index("const keepPrevious ="):STUDIO.index("const markOpened")]
    assert "storedProject()" in keep and "Go back to it" in keep


def test_next_pair_follows_the_list_the_pair_came_from():
    assert "onOpenStudio={matchToStudio}" in APP
    assert "if (fromMatch) return finder.next();" in APP
    hook = (SRC / "hooks" / "useMatchFinder.js").read_text(encoding="utf-8")
    fn = hook[hook.index("const next = () =>"):hook.index("return { options, brief,")]
    assert "if (at >= rows.length) return null;" in fn
    assert "That was the last pair" in APP, "the end of the list never re-opens a pair over your work"
