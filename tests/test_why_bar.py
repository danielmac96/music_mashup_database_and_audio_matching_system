"""The "Why this pair" bar (frontend/src/why.js) reads the server's arithmetic:
run under Node against the real route on a scored synthetic library, its parts
add up to each row's stored total. Also the scoped dock's vocal-first order."""
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
SRC = ROOT / "frontend" / "src"


def _bundle(tmp_path):
    node = shutil.which("node")
    if not node or not (ROOT / "frontend" / "node_modules" / "esbuild").exists():
        pytest.skip("needs Node and frontend/node_modules (npm install)")
    out = tmp_path / "why.mjs"
    local = ROOT / "frontend" / f".why-test-build-{tmp_path.name}.mjs"
    local.write_text(
        "import { build } from 'esbuild';\n"
        f"await build({{ entryPoints: [{json.dumps(str(SRC / 'why.js'))}], "
        "bundle: true, format: 'esm', platform: 'neutral', logLevel: 'error', "
        f"outfile: {json.dumps(str(out))} }});\n", encoding="utf-8")
    try:
        subprocess.run([node, str(local)], check=True, cwd=ROOT / "frontend")
    finally:
        local.unlink(missing_ok=True)
    return node, out


def _run(tmp_path, body: str, data: dict):
    node, mod = _bundle(tmp_path)
    (tmp_path / "data.json").write_text(json.dumps(data), encoding="utf-8")
    script = tmp_path / "run.mjs"
    script.write_text(
        f'import * as T from "{mod.as_uri()}";\nimport fs from "node:fs";\n'
        f'const D = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "data.json"))}, "utf8"));\n'
        f"{body}\n", encoding="utf-8")
    res = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    out = tmp_path_factory.mktemp("why")
    spec = importlib.util.spec_from_file_location("synth_library",
                                                  ROOT / "scripts" / "synth_library.py")
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    synth.generate(out, 60, seed=5, planted=6)
    mp = pytest.MonkeyPatch()
    mp.setenv("MASHUP_DB_PATH", str(out / "mashup.db"))
    mp.setenv("MASHUP_AUDIO_ROOT", str(out / "audio"))
    mp.setenv("MASHUP_SETTINGS_DIR", str(out / "settings"))
    import config
    importlib.reload(config)
    import database.models as m
    importlib.reload(m)
    from matcher.match import score_all_pairs
    score_all_pairs(db_path=m.DB_PATH)
    import api.routes.mashups as mashups
    importlib.reload(mashups)
    import api.server as server
    importlib.reload(server)
    client = TestClient(server.app)
    got = client.get("/api/mashups", params={
        "order": "score", "limit": 500, "max_per_song": 0,
        "combo_type": "vocal_over_instrumental"}).json()
    yield got
    mp.undo()


def test_the_listing_sends_the_weights_it_ranked_with(scored):
    tune = scored["tune"]
    assert set(tune) == {"match", "section", "slot", "original", "effort", "dropinBonus", "alpha"}
    assert abs(sum(tune["match"].values()) - 1.0) < 1e-9
    assert tune["alpha"] == 0.0                      # no model: the rule's totals
    assert len(scored["candidates"]) > 40


def test_the_bars_parts_add_up_to_the_stored_total(scored, tmp_path):
    """match + section + slot + original + effort is the rule's own stored total (to the
    stored terms' rounding), and the learned part is the model's change."""
    rows = [r for r in scored["candidates"] if r.get("score_section") is not None]
    out = _run(tmp_path, """
      console.log(JSON.stringify(D.rows.map((r) => T.whyTerms(r, D.tune))));
    """, {"rows": rows, "tune": scored["tune"]})
    for t, r in zip(out, rows):
        rule = t["match"] + t["section"] + t["slot"] + t["original"] + t["effort"]
        assert abs(rule - r["score_rule"]) < 2e-3
        assert t["learned"] == 0 and t["total"] == r["score_total"]
        assert t["effort"] <= 0


def test_a_scoped_dock_keeps_vocal_pairs_first(tmp_path):
    """§9 item 6, the client half: whatever the tier grouping did, a
    dock scoped to one track lists its vocal pairs before any
    instrumental-over-instrumental row — the server's own leading key for a
    scoped list — and keeps each half's order."""
    rows = [{"id": 1, "combo_type": "instrumental_over_instrumental"},
            {"id": 2, "combo_type": "vocal_over_instrumental"},
            {"id": 3, "combo_type": "instrumental_over_instrumental"},
            {"id": 4, "combo_type": "vocal_over_instrumental"},
            {"id": 5}]
    out = _run(tmp_path, "console.log(JSON.stringify(T.vocalPairsFirst(D.rows).map((r) => r.id)));",
               {"rows": rows})
    assert out == [2, 4, 5, 1, 3]
    src = (ROOT / "frontend" / "src" / "hooks" / "usePairDock.js").read_text(encoding="utf-8")
    assert "if (selectedTrackId != null) out = vocalPairsFirst(out);" in src
