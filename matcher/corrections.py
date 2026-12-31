"""matcher/corrections.py — what a Studio rating teaches beyond its star
(readme §5.8).

A star given in Studio judges the mashup as it was set up there, which is not
always the one the app suggested: the vocal slid to another bar or section, the
bed moved to another key. ``studio_ratings`` keeps both. For each such rating
this module says what was heard and what had been suggested, so that training
can use the first as the example and, when the result was loved, the second as
a weaker one that needed correcting.

Read here: the transpose, the landing bar and the two sections, because those
are what a pairing's scored row describes. A nudge of a few ms, the tempo, the
levels, the EQ and the fades say nothing about whether two records fit, and are
left where they are stored.

The heard version is priced by the overlay's own ``score_placement`` with the
landing and the transpose forced, so a corrected example's features are the ones
the scorer would have stored had it suggested exactly that.

``as_rated`` reads the same standing ratings for Studio, which opens a pair you
corrected the way you last rated it."""
from __future__ import annotations

import logging
from typing import Dict, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

Key = Tuple[int, int, Optional[int], Optional[int]]

# Moving the bed under the vocal by less than this is timing, not another bar.
MOVED_BEATS = 2.0


class Correction(NamedTuple):
    """One standing Studio rating of a mashup that was changed first."""
    key: Key                        # the pairing that was heard and rated
    suggested: Optional[Key]        # the pairing the app had put there
    rating: int
    shift: Optional[int]            # the bed's transpose as heard; None = as suggested
    vocal_sec: Optional[float]      # this second of the vocal …
    bed_sec: Optional[float]        # … met this second of the bed; None = as suggested


def _transpose(vocal: dict, bed: dict, which: str) -> Optional[int]:
    """The bed's semitones against the vocal's: what the pair's key is."""
    b = (bed.get(which) or {}).get("semitones")
    if b is None:
        return None
    return int(round(b - ((vocal.get(which) or {}).get("semitones") or 0.0)))


def read(row: dict) -> Optional[Correction]:
    """The correction a studio_ratings row records, or None when the mashup was
    rated as suggested, or nothing had been suggested."""
    mix = row.get("mix") or {}
    lanes = {l.get("role"): l for l in reversed(mix.get("lanes") or [])}
    vocal, bed = lanes.get("vocal"), lanes.get("bed")
    if vocal is None or bed is None or vocal.get("song_id") != row["vocal_song_id"] \
            or bed.get("song_id") != row["inst_song_id"]:
        return None
    key = (row["vocal_song_id"], row["inst_song_id"], row["vocal_section"],
           row["inst_section"])
    was, now = _transpose(vocal, bed, "suggested"), _transpose(vocal, bed, "final")
    armed = mix.get("suggested_sections") or {}
    suggested = None
    if armed.get("vocal") is not None and armed.get("bed") is not None:
        suggested = (key[0], key[1], armed["vocal"], armed["bed"])
    if was is None or suggested is None:
        return None
    timing = mix.get("timing") or {}
    beats = timing.get("shift_beats")
    moved = beats is not None and abs(beats) >= MOVED_BEATS
    if was == now and not moved and suggested == key:
        return None
    # Another section is another placement whatever the beats say.
    placed = moved or suggested != key
    return Correction(key, suggested, int(row["rating"]),
                      now if now is not None and now != was else None,
                      timing.get("vocal_sec") if placed else None,
                      timing.get("bed_sec") if placed else None)


def _standing_rows(conn, pair: Optional[Tuple[int, int]] = None):
    """Every Studio rating whose verdict still stands, oldest first, as
    (key, row, correction or None). `pair` keeps one song pair's."""
    import json
    where, args = "", ()
    if pair is not None:
        where, args = " AND s.vocal_song_id = ? AND s.inst_song_id = ?", tuple(pair)
    for r in conn.execute(
            """SELECT s.vocal_song_id, s.inst_song_id, s.vocal_section, s.inst_section,
                      s.rating, s.mix_json, s.id, s.created_at
               FROM studio_ratings s JOIN pair_feedback f
                 ON f.vocal_song_id = s.vocal_song_id AND f.inst_song_id = s.inst_song_id
                AND f.vocal_section IS s.vocal_section AND f.inst_section IS s.inst_section
               WHERE s.cleared_at IS NULL AND s.sections_stale = 0
                 AND COALESCE(f.sections_stale, 0) = 0
                 AND s.vocal_section IS NOT NULL AND s.inst_section IS NOT NULL
                 AND f.rating = s.rating AND f.created_at <= s.created_at"""
            + where + " ORDER BY s.id", args):
        row = dict(zip(("vocal_song_id", "inst_song_id", "vocal_section",
                        "inst_section", "rating"), r[:5]))
        row["id"], row["created_at"] = r[6], r[7]
        try:
            row["mix"] = json.loads(r[5])
            found = read(row)
        except (TypeError, ValueError, KeyError, AttributeError):
            log.warning("unreadable Studio rating skipped", exc_info=True)
            continue
        yield tuple(r[:4]), row, found


def standing(conn) -> Dict[Key, Correction]:
    """The correction behind each verdict that came from Studio: the newest
    rating of a pairing there, unless it was taken back, its sections were
    re-cut away, or the pairing has since been rated somewhere else."""
    out: Dict[Key, Correction] = {}
    for key, _row, found in _standing_rows(conn):
        out.pop(key, None)          # the newest one stands, corrected or not
        if found is not None:
            out[key] = found
    return out


def as_rated(conn, vocal_song_id: int, inst_song_id: int,
             vocal_section: Optional[int] = None,
             inst_section: Optional[int] = None) -> Optional[dict]:
    """How you last set a pair up in Studio, for Studio to open it that way
    again (readme §5.14): the newest standing correction of the song pair whose
    heard or suggested pairing is the one being opened (any of the pair's, with
    no sections given). None when the pair was never changed before a star, or
    that star no longer stands. Says what was heard; never a score."""
    newest: Dict[Key, Tuple[dict, Optional[Correction]]] = {}
    for key, row, found in _standing_rows(conn, (vocal_song_id, inst_song_id)):
        newest.pop(key, None)
        newest[key] = (row, found)
    opened = None
    if vocal_section is not None and inst_section is not None:
        opened = (vocal_song_id, inst_song_id, vocal_section, inst_section)
    best = None
    for row, c in newest.values():
        if c is None or (opened is not None and opened not in (c.key, c.suggested)):
            continue
        if best is None or row["id"] > best[0]["id"]:
            best = (row, c)
    if best is None:
        return None
    row, c = best
    if opened is not None and opened != c.key:
        # Opened at the suggestion you moved away from: a judgement of that
        # pairing given since (a star in Studio as suggested, or in the pair
        # list) describes it as suggested, so the older correction yields.
        later = newest.get(opened)
        if later is not None and later[0]["id"] > row["id"]:
            return None
        judged = conn.execute(
            """SELECT created_at FROM pair_feedback
               WHERE vocal_song_id = ? AND inst_song_id = ?
                 AND vocal_section IS ? AND inst_section IS ?""", opened).fetchone()
        if judged is not None and judged[0] is not None and row["created_at"] is not None \
                and judged[0] > row["created_at"]:
            return None
    mix = row["mix"]
    lanes = {l.get("role"): l for l in reversed(mix.get("lanes") or [])}
    vocal = lanes["vocal"].get("final") or {}
    bed = lanes["bed"].get("final") or {}
    timing = mix.get("timing") or {}
    beats = timing.get("shift_beats")
    changed = [name for name, yes in (
        ("key", c.shift is not None),
        ("bar", beats is not None and abs(beats) >= MOVED_BEATS),
        ("section", c.suggested != c.key)) if yes]
    return {"vocal_section": c.key[2], "inst_section": c.key[3],
            "suggested_sections": {"vocal": c.suggested[2], "bed": c.suggested[3]},
            "rating": c.rating, "rated_at": row["created_at"], "changed": changed,
            "vocal_semitones": vocal.get("semitones"), "bed_semitones": bed.get("semitones"),
            "vocal_sec": timing.get("vocal_sec"), "bed_sec": timing.get("bed_sec"),
            "vocal_start_sec": vocal.get("start_sec"), "vocal_end_sec": vocal.get("end_sec")}


def heard_row(c: Correction, db) -> Optional[dict]:
    """The scored row of what was heard: the pairing at the bar and transpose
    it was rated at. None when it cannot be priced (a song or section is gone,
    the section has no bar lines)."""
    from matcher.match import pair_context
    from matcher.overlay import _section, score_placement
    from matcher.phrase_align import _downbeats
    from matcher.sections import place_pair
    ctx = pair_context(c.key[0], c.key[1], db)
    if ctx is None or ctx["timing_ctx"] is None:
        return None
    v = _section(ctx["sections_of"](c.key[0]), c.key[2])
    b = _section(ctx["sections_of"](c.key[1]), c.key[3])
    if v is None or b is None:
        return None
    rate, timing = ctx["stretch"], ctx["timing_ctx"]
    placed = place_pair(v, b, rate, timing, shift=c.shift)
    if c.vocal_sec is not None and c.bed_sec is not None \
            and placed.get("alignment_downbeat") is not None:
        lands: List[float] = _downbeats(b)
        # The bed second under the vocal phrase's downbeat, as it was heard.
        at = c.bed_sec + (placed["alignment_downbeat"] - c.vocal_sec) * rate
        k = min(range(len(lands)), key=lambda j: abs(lands[j] - at), default=None)
        bar = (lands[-1] - lands[0]) / (len(lands) - 1) if len(lands) > 1 else 2.0
        if k is not None and abs(lands[k] - at) <= bar / 2.0:
            there = place_pair(v, b, rate, timing, landings=[k], shift=c.shift)
            if there.get("bed_landing_sec") is not None:
                placed = there
    if placed.get("bed_landing_sec") is None:
        return None
    return score_placement(ctx, v, b, placed)
