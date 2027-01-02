"""Does matching two songs on loudness help? A blind listening test.

The rule gives `energy_score` (how alike the two stems' loudness ranks in the
library) 17 % of the match, though playback levels the bed to the vocal anyway.
This script lists the pairs that would change if that weight went to the key
term instead, so the choice is made by ear. It changes no ranking and never
writes to the library: the other order is worked out on a temporary copy of the
database, through the dock's own listing, and the copy is deleted.

    python scripts/loudness_listen.py             # 20 that enter + 20 that leave, mixed
    python scripts/loudness_listen.py --result    # once rated: which group won

The list does not say which pair is from which group. Rate each in the app
(paste the "A + B" line into the pair dock's search), then ask for the result.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COMBO = "vocal_over_instrumental"
# settings weight → the row's column
TERMS = {"bpm_score": "score_bpm", "key_score": "score_key", "energy_score": "score_energy",
         "timbre_score": "score_timbre", "collision_score": "score_collision"}
DEPTH = 3000            # how far down the two orders are compared
MIN_RATED = 10          # of each group, before a result means anything


def _readonly(db: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _settings() -> dict:
    from config import current_float, current_match_weights
    return {"weights": current_match_weights(COMBO),
            "section": current_float("section_weight"),
            "effort": current_float("effort_weight")}


def rule_total(row, weights: dict, section: float, effort: float) -> float:
    """match._apply_section_fit's total, from a stored row."""
    whole = sum((row[col] or 0.0) * weights.get(k, 0.0) for k, col in TERMS.items())
    if row["score_section"] is not None:
        whole = (1.0 - section) * whole + section * row["score_section"]
    return whole * (1.0 - effort * (row["score_effort"] or 0.0))


def without_loudness(weights: dict) -> dict:
    out = dict(weights)
    out["key_score"] = out.get("key_score", 0.0) + out.get("energy_score", 0.0)
    out["energy_score"] = 0.0
    return out


def _reprice(copy: Path, cfg: dict, alpha: float) -> dict:
    """Move every vocal row of the COPY to its total without the loudness term.
    Returns how many rows there were and how many the stored weights explain."""
    new = without_loudness(cfg["weights"])
    with closing(sqlite3.connect(copy)) as conn, conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT id, {', '.join(TERMS.values())}, score_section, score_effort, score_total,"
            " score_rule, model_prob FROM mashup_candidates WHERE combo_type = ?",
            (COMBO,)).fetchall()
        moved, explained = [], 0
        for r in rows:
            before = rule_total(r, cfg["weights"], cfg["section"], cfg["effort"])
            stored = r["score_rule"] if r["score_rule"] is not None else r["score_total"]
            explained += abs(before - stored) < 0.002
            share = 1.0 if r["model_prob"] is None else 1.0 - alpha
            delta = rule_total(r, new, cfg["section"], cfg["effort"]) - before
            moved.append((r["score_total"] + share * delta, r["id"]))
        conn.executemany("UPDATE mashup_candidates SET score_total = ? WHERE id = ?", moved)
    return {"rows": len(rows), "explained": explained}


def _order(db: Path, limit: int) -> list:
    """The dock's "Best in library", vocal pairs, in order."""
    from database.models import get_candidates_enriched
    return get_candidates_enriched(combo_type=COMBO, order="easy", limit=limit,
                                   max_per_song=3, max_per_song_pair=1, db_path=db)


def _key(row) -> tuple:
    return int(row["vocal_song_id"]), int(row["inst_song_id"])


def changed(before: list, after: list, want: int, judged=frozenset()) -> tuple:
    """(entering, leaving, n): the first ``want`` unjudged pairs of each kind at
    the shallowest list length n where both kinds have that many."""
    longest = max(len(before), len(after))
    n = min(want, longest)
    while True:
        old, new = {_key(r) for r in before[:n]}, {_key(r) for r in after[:n]}
        enter = [r for r in after[:n] if _key(r) not in old | judged]
        leave = [r for r in before[:n] if _key(r) not in new | judged]
        if min(len(enter), len(leave)) >= want or n >= longest:
            return enter[:want], leave[:want], n
        n = min(n + 10, longest)


def _judged(conn) -> set:
    return {(int(r[0]), int(r[1])) for r in conn.execute(
        "SELECT DISTINCT vocal_song_id, inst_song_id FROM pair_feedback")}


def build(db: Path, out: Path, want: int = 20, seed=None) -> dict:
    """Write the blind list to ``out`` and return it with what was compared."""
    from matcher.learning import active_blender
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="listen_") as tmp:
        copy = Path(tmp) / "copy.db"
        with closing(_readonly(db)) as src, closing(sqlite3.connect(copy)) as dst:
            judged = _judged(src)
            src.backup(dst)
        blender = active_blender(copy)
        before = _order(copy, DEPTH)
        stats = _reprice(copy, _settings(), blender.alpha if blender else 0.0)
        after = _order(copy, DEPTH)
    enter, leave, n = changed(before, after, want, judged)
    pairs = [{"group": g, "vocal": _key(r)[0], "bed": _key(r)[1]}
             for g, rows in (("enters", enter), ("leaves", leave)) for r in rows]
    random.Random(seed).shuffle(pairs)
    made = {"made_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "top": n, "pairs": pairs, **stats}
    out.write_text(json.dumps(made, indent=1), encoding="utf-8")
    return made


def ratings(db: Path, made: dict) -> dict:
    """{group: [stars]}: the newest star given to each listed pair, on any of
    its sections, since the list was made."""
    got = {"enters": [], "leaves": []}
    with closing(_readonly(db)) as conn:
        for p in made["pairs"]:
            r = conn.execute(
                "SELECT COALESCE(rating, CASE verdict WHEN 'love' THEN 5 WHEN 'ok' THEN 3"
                " ELSE 1 END) FROM pair_feedback WHERE vocal_song_id = ? AND"
                " inst_song_id = ? AND created_at >= ? ORDER BY created_at DESC, id DESC",
                (p["vocal"], p["bed"], made["made_at"])).fetchone()
            if r:
                got[p["group"]].append(int(r[0]))
    return got


def chance(a: list, b: list, rounds: int = 10000) -> float:
    """How often shuffled labels give a gap in mean stars at least this big."""
    gap = abs(sum(a) / len(a) - sum(b) / len(b))
    pool, rng, hits = a + b, random.Random(0), 0
    for _ in range(rounds):
        rng.shuffle(pool)
        x, y = pool[:len(a)], pool[len(a):]
        hits += abs(sum(x) / len(x) - sum(y) / len(y)) >= gap - 1e-9
    return (hits + 1) / (rounds + 1)


def verdict(got: dict) -> str:
    a, b = got["enters"], got["leaves"]
    lines = [f"{name}: {len(s)} rated, "
             + (f"{sum(s) / len(s):.2f} stars on average, {sum(x >= 4 for x in s)} rated 4-5"
                if s else "nothing to average")
             for name, s in (("Would come in without the loudness match", a),
                             ("Would drop out without it", b))]
    if min(len(a), len(b)) < MIN_RATED:
        return "\n".join(lines + [f"Too few to tell: rate at least {MIN_RATED} of each."])
    p = chance(a, b)
    if p >= 0.1:
        said = "No clear winner: a gap this size is often luck. Leaving the ranking alone is fine."
    elif sum(a) / len(a) > sum(b) / len(b):
        said = "You prefer the pairs that come in: drop the loudness match."
    else:
        said = "You prefer the pairs that drop out: keep the loudness match."
    return "\n".join(lines + [f"{said} (chance of this gap by luck: {p:.0%})"])


def _names(db: Path) -> dict:
    with closing(_readonly(db)) as conn:
        return {int(r["id"]): r["title"] or f"song {r['id']}"
                for r in conn.execute("SELECT id, title FROM songs")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", type=Path, default=None, help="mashup.db (default: the live one)")
    ap.add_argument("--out", type=Path, default=None,
                    help="the list (default: <data_dir>/bench/loudness_listen.json)")
    ap.add_argument("--pairs", type=int, default=20, help="pairs per group")
    ap.add_argument("--result", action="store_true", help="read the ratings back")
    ap.add_argument("--again", action="store_true", help="replace a list already made")
    args = ap.parse_args(argv)
    import config
    db = args.db or Path(config.DB_PATH)
    out = args.out or Path(config.DATA_DIR) / "bench" / "loudness_listen.json"
    if args.result:
        if not out.exists():
            print("No list yet: run this without --result first.")
            return 1
        print(verdict(ratings(db, json.loads(out.read_text(encoding="utf-8")))))
        return 0
    if out.exists() and not args.again:
        made = json.loads(out.read_text(encoding="utf-8"))
        print("The list you already have (--again makes a new one):")
    else:
        made = build(db, out, max(1, args.pairs))
        if made["explained"] < 0.99 * made["rows"]:
            print("Some stored scores were made with other weights or an older version: "
                  "run Score library, then this again with --again.")
    if not made["pairs"]:
        print("Nothing would change: no scored vocal pairs, or the two orders agree.")
        return 0
    names = _names(db)
    # The dock's search reads 100 characters and matches part of a title.
    print(f"{len(made['pairs'])} pairs in mixed order, from the top {made['top']} of each list.\n"
          "The first song is the vocal, the second the bed. Paste a line into the "
          "pair dock's search, loop it and rate it 1-5.\n")
    for i, p in enumerate(made["pairs"], 1):
        print(f"{i:3}. {names.get(p['vocal'], '?')[:45].strip()} + {names.get(p['bed'], '?')[:45].strip()}")
    print("\nWhen you have rated them, run this again with --result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
