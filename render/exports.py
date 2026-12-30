"""
render/exports.py — chosen pairs as a CSV (the dock's top N, or ★ Keepers).

One row per pair: both sides, sections, landing tempo and key, the bed's
transpose, measured harmony, note, and its start time if the list were played
back to back, `PLAY_BARS` bars each at its landing tempo.

A pair row is the dict `get_candidates_enriched` / `candidate_for_pair`
returns. A pair lands at the vocal's tempo and key with the bed transposed by
`matcher/recipe.bed_shift` — the one transpose (readme §7).
"""
from __future__ import annotations

import csv
import io
from typing import Dict, List, Optional, Sequence

from matcher.recipe import bed_shift

CSV_COLUMNS = (
    "position", "vocal_artist", "vocal_title", "vocal_section", "vocal_start",
    "vocal_end", "bed_artist", "bed_title", "bed_section", "bed_start", "bed_end",
    "landing_bpm", "landing_key", "bed_shift_st", "bed_bpm", "bed_key",
    "harmony_pct", "bass_clash", "nudge_ms", "loop_bed_x", "score_pct",
    "start", "note",
)
# How long one mashup plays in the list's running time, in bars of its
# landing tempo: the vocal section is what is layered, not how long it stays on.
PLAY_BARS = 32


def mmss(secs: Optional[float]) -> str:
    if secs is None:
        return ""
    n = max(0, int(round(secs)))
    return f"{n // 60}:{n % 60:02d}"


def landing(item: Dict) -> Dict:
    """Where a pair lands: the vocal's tempo (or the stored target) and key,
    the bed's transpose, and how long it plays."""
    bpm = item.get("target_bpm") or item.get("vocal_bpm")
    start, end = item.get("vocal_section_start"), item.get("vocal_section_end")
    dur = (end - start) if start is not None and end is not None and end > start else None
    plays = PLAY_BARS * 240.0 / float(bpm) if bpm else dur
    return {"bpm": float(bpm) if bpm else None,
            "camelot": item.get("vocal_camelot") or None,
            "secs": plays, "bed_shift": bed_shift(item)}


def _rows(items: Sequence[Dict]) -> List[Dict]:
    """One row per pair, in list order, with its start if played back to back."""
    out, t = [], 0.0
    for n, it in enumerate(items, start=1):
        land = landing(it)
        fit = it.get("score_key") if it.get("harmonic_shift") is not None else None
        out.append({
            "position": n,
            "vocal_artist": it.get("vocal_artist") or "",
            "vocal_title": it.get("vocal_title") or "",
            "vocal_section": it.get("vocal_section_label") or "",
            "vocal_start": mmss(it.get("vocal_section_start")),
            "vocal_end": mmss(it.get("vocal_section_end")),
            "bed_artist": it.get("inst_artist") or "",
            "bed_title": it.get("inst_title") or "",
            "bed_section": it.get("inst_section_label") or "",
            "bed_start": mmss(it.get("inst_section_start")),
            "bed_end": mmss(it.get("inst_section_end")),
            "landing_bpm": f"{land['bpm']:.1f}" if land["bpm"] else "",
            "landing_key": land["camelot"] or "",
            "bed_shift_st": "" if land["bed_shift"] is None else f"{land['bed_shift']:+d}",
            "bed_bpm": f"{it['inst_bpm']:.1f}" if it.get("inst_bpm") else "",
            "bed_key": it.get("inst_camelot") or "",
            "harmony_pct": "" if fit is None else str(round(float(fit) * 100)),
            "bass_clash": "yes" if it.get("bass_clash") else "",
            "nudge_ms": "" if it.get("alignment_offset") is None
                        else str(round(float(it["alignment_offset"]) * 1000)),
            "loop_bed_x": str(it.get("section_loop_repeats") or "")
                          if (it.get("section_loop_repeats") or 1) > 1 else "",
            "score_pct": "" if it.get("score_percentile") is None
                         else str(round(float(it["score_percentile"]) * 100)),
            "start": mmss(t),
            "note": it.get("note") or "",
        })
        t += land["secs"] or 0.0
    return out


def pairs_csv(items: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in _rows(items):
        w.writerow(r)
    return buf.getvalue()
