"""Mashup suggestion endpoints: score the library, browse ranked candidates,
and fetch an actionable section-level plan for a pair."""
from __future__ import annotations

import logging
import re
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from database.models import (
    RATED_FILTERS,
    get_conn,
    BPM_BANDS, ENERGY_BANDS, ERA_BANDS, VERDICTS, best_bed_per_vocal,
    brief_options, brief_sql, songs_of_genre,
    candidate_filter_options, exclude_track, get_candidates_enriched,
    delete_pair_feedback, get_pair_feedback, hide_pair, include_track,
    list_hidden, unhide_pair,
    SECTION_TERM_ORDERS, upsert_pair_feedback, verdict_for_rating,
    FEEDBACK_REASONS, set_pair_feedback_reasons,
)

from api import jobs
from api.workers import match_worker
from matcher.effort import dominant_component, effort_label
from matcher.phrase_align import play_spans
from matcher.match import compute_stretch_factor
from matcher.recipe import alignment_reason, bed_shift, pair_recipe
from matcher.plan import build_mashup_plan

router = APIRouter()

_COMBO_TYPES = {"vocal_over_instrumental", "instrumental_over_instrumental"}

# "score" and "uncertain" rank the composite; the rest rank one section term
# each (see SECTION_TERM_ORDERS). All of them are the SQL's, not a re-sort of
# the returned page.
_ORDERS = {"score", "easy", "dropin", "uncertain", "tier"} | set(SECTION_TERM_ORDERS)

# What the dominant effort component means in the DAW, for the chip's tooltip.
_EFFORT_REASONS = {
    "stretch_cost": "needs a big time-stretch",
    "pitch_cost": "needs a wide transpose",
    "tempo_fold_cost": "half/double-time — re-cut the bed's phrases",
    "grid_cost": "weak beat grid — expect manual beatgridding",
    "key_certainty_cost": "key is uncertain — the suggested shift is a guess",
    "downbeat_cost": "unsure bar 1 — check the downbeat by ear",
}


@router.post("/score")
def queue_score(background: BackgroundTasks,
                bpm_max_diff: Optional[float] = None,
                key_min_score: Optional[float] = None,
                scorer: str = "auto") -> dict:
    """Score every qualifying pair in the library into mashup_candidates.

    bpm_max_diff / key_min_score override the config pre-filter thresholds so the
    user can widen (more candidates) or narrow (only tight matches) the set.
    scorer: 'auto' (model if active, else heuristic) | 'heuristic' | 'model'."""
    if bpm_max_diff is not None and not (0 < bpm_max_diff <= 60):
        raise HTTPException(status_code=400, detail="bpm_max_diff must be in (0, 60]")
    if key_min_score is not None and not (0 <= key_min_score <= 1):
        raise HTTPException(status_code=400, detail="key_min_score must be in [0, 1]")
    if scorer not in ("auto", "heuristic", "model"):
        raise HTTPException(status_code=400,
                            detail="scorer must be auto|heuristic|model")
    job_id = jobs.new_job(kind="match", message="Queued for pair scoring")
    background.add_task(match_worker.run, job_id, bpm_max_diff, key_min_score, scorer)
    return {"job_id": job_id}


@router.get("/freshness")
def freshness() -> dict:
    """Whether the pairs are stale: how many analysed tracks changed since the
    last Score library run began, and the scoring job running now, if any."""
    from database.models import pairs_freshness
    out = pairs_freshness()
    running = [j for j in jobs.list_jobs()
               if j.get("kind") == "match" and j.get("status") in ("queued", "running")]
    out["running_job_id"] = running[0]["id"] if running else None
    return out


def _count_judgments() -> int:
    try:
        from database.models import get_conn
        conn = get_conn()
        try:
            return conn.execute("SELECT COUNT(*) FROM pair_feedback").fetchone()[0]
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — the badge is never worth a 500
        return 0


@router.get("/scorer-status")
def scorer_status() -> dict:
    """What the 'auto' scorer would use right now — drives the Mashups badge."""
    try:
        from matcher.model_scorer import load_active_model
        bundle = load_active_model()
    except Exception:  # noqa: BLE001
        bundle = None
    if not bundle:
        # The judgement count matters MOST here: the heuristic is what you rank
        # with while collecting the verdicts a model needs. It was only counted
        # for an active model, so the rail read "0 judged" however many you gave.
        return {"scorer": "heuristic", "model_version": None, "auc": None,
                "n_judgments": _count_judgments()}
    metrics = bundle.get("metrics") or {}
    cv = metrics.get("cv") or {}

    # What the model was actually trained on, so the badge is a claim and not a
    # decoration. An AUC with no idea how many judgments or mixes are behind it
    # invites more trust than it has earned.
    counts: dict = {}
    try:
        from database.models import get_conn
        conn = get_conn()
        row = conn.execute(
            "SELECT config_json FROM datasets WHERE id=?",
            (bundle.get("dataset_id"),)).fetchone()
        n_judged = conn.execute("SELECT COUNT(*) FROM pair_feedback").fetchone()[0]
        conn.close()
        import json as _json
        cfg = _json.loads((row["config_json"] if row else None) or "{}")
        counts = {
            "n_judgments": n_judged,
            "n_mixes": max(0, (cfg.get("n_groups") or 0) - 1),  # "user" is one
        }
    except Exception:  # noqa: BLE001 — the badge is never worth a 500
        counts = {}

    return {
        "scorer": "model",
        "model_version": bundle.get("version"),
        "auc": metrics.get("roc_auc"),
        "in_sample": metrics.get("in_sample"),
        "cv_scheme": cv.get("scheme"),
        **counts,
    }


def _with_playback_terms(rows: list) -> list:
    """The instant preview (T1.7) arms the bed at the vocal's tempo and pitch on
    every keypress. Deriving these here keeps one implementation of the Camelot
    math — recomputing it in JS would silently drift from the T1.2 fix — and
    costs the browser no extra round-trip per row."""
    from matcher.recipe import harmony_unsure_below
    unsure_below = harmony_unsure_below() if rows else None
    for r in rows:
        # The shift the card prints is the shift that plays: measured harmony
        # when it is sure, Camelot otherwise (matcher/recipe.bed_shift).
        r["semitone_shift"] = bed_shift(r, unsure_below)
        r["stretch_factor"] = compute_stretch_factor(
            r.get("vocal_bpm") or 0.0, r.get("inst_bpm") or 0.0)
        # Where the pair starts sounding: the vocal at its phrase pickup, the
        # bed at the point under it (phrase_align.play_spans — the dock loop,
        # the mini studio, Studio and the FL session all read these).
        spans = play_spans(r, r["stretch_factor"] or 1.0)
        r["vocal_play_start"] = spans["vocal_play_start"] if spans else None
        r["bed_play_start"] = spans["bed_play_start"] if spans else None
        r["play_lead"] = spans["play_lead"] if spans else None
        # With its phrase window, the pair plays the window and stops at its
        # end (None: the sections' ends, as before the window was stored).
        r["vocal_play_end"] = spans["vocal_play_end"] if spans else None
        r["bed_play_end"] = spans["bed_play_end"] if spans else None
        # Phase C: the effort bucket and the cost that dominates it, derived
        # here so the chip and its tooltip use one definition of "Heavy".
        effort = r.get("score_effort")
        if effort is None:
            r["effort_label"] = None
            r["effort_reason"] = None
            continue
        sf = r["stretch_factor"]
        r["effort_label"] = effort_label(
            float(effort), r["semitone_shift"],
            abs(sf - 1.0) * 100.0 if sf else None)
        parts = {
            "stretch_cost": r.get("effort_stretch") or 0.0,
            "pitch_cost": r.get("effort_pitch") or 0.0,
            "tempo_fold_cost": r.get("effort_tempo_fold") or 0.0,
            "grid_cost": r.get("effort_grid") or 0.0,
            "key_certainty_cost": r.get("effort_key_certainty") or 0.0,
            "downbeat_cost": r.get("effort_downbeat") or 0.0,
        }
        r["effort_reason"] = _EFFORT_REASONS.get(dominant_component(parts))
    _with_recipes(rows)
    return rows


def _with_recipes(rows: list, target_of=None) -> None:
    """Attach matcher.recipe.pair_recipe to every row: what is done to the pair
    (stretch, fold, transpose, nudge, loop, level, high-pass) and what to watch
    for. One query for the page's stem facts; a recipe is a description, so a
    failure here leaves the rows without one rather than failing the list."""
    if not rows:
        return
    try:
        from database import models as _models
        ids = {r.get(k) for r in rows for k in ("vocal_song_id", "inst_song_id")}
        facts = _models.get_stem_facts(ids, db_path=_models.DB_PATH)
    except Exception:  # noqa: BLE001 — degrade, don't 500
        logging.getLogger(__name__).warning("could not read stem facts for recipes",
                                            exc_info=True)
        facts = {}
    from matcher.compat import (confidence_tier, dropin, pair_compat, slot_floor,
                                slot_reason)
    from matcher.recipe import harmony_unsure_below
    unsure_below = harmony_unsure_below()
    # The slot a Drop-in must reach — read only for a page that has a slot.
    floor = (slot_floor() if any(r.get("score_slot") is not None for r in rows)
             else None)
    for r in rows:
        r["recipe"] = pair_recipe(r, facts,
                                  target_bpm=target_of(r) if target_of else None,
                                  unsure_below=unsure_below)
        # Decided once, server-side: the card's "?" and the WATCH row agree.
        r["harmonic_sure"] = r["recipe"]["harmonic_sure"]
        # The tier and the key/tempo/genre summary, one definition each
        # (matcher/compat.py); the tier= filter and order=tier are its SQL twin.
        r["confidence_tier"] = confidence_tier(r.get("score_percentile"),
                                               r["harmonic_sure"])
        r["compat"] = pair_compat(r, facts)
        # Drop-in, decided once (matcher/compat.dropin); dropin=1 and the
        # order keys are its SQL twin. The slot in words rides along for the
        # expanded card.
        r["dropin"], r["dropin_reason"] = dropin(r, floor)
        r["slot_reason"] = slot_reason(r)
        # No longer a stored column (schema migration 3); the dock's rows, the
        # Studio layer picker and the timing pills still read `reason`. A set
        # item frozen before the migration keeps the sentence it was saved with.
        if not r.get("reason"):
            r["reason"] = alignment_reason(r)


def _with_scope_rank(rows: list, vocal_song_id: Optional[int],
                     inst_song_id: Optional[int]) -> None:
    """On a list scoped to one track, each row's partner rank among all of that
    track's partners (scope_rank of scope_total) — the card's headline there.
    Unscoped (or scoped to both sides) the rows carry nothing extra."""
    if (vocal_song_id is None) == (inst_song_id is None):
        return
    from database.models import partner_ranks
    side = "vocal" if vocal_song_id is not None else "instrumental"
    me = vocal_song_id if vocal_song_id is not None else inst_song_id
    other = "inst_song_id" if side == "vocal" else "vocal_song_id"
    # Ranked within each combo type: a bed-over-bed row ranks among this
    # track's bed partners, not among its vocal-over-bed ones.
    by_combo: dict = {}
    for r in rows:
        combo = r.get("combo_type") or "vocal_over_instrumental"
        if combo not in by_combo:
            try:
                by_combo[combo] = partner_ranks(me, side, combo_type=combo)
            except Exception:  # noqa: BLE001 — a headline is never worth a 500
                logging.getLogger(__name__).warning("could not rank partners",
                                                    exc_info=True)
                by_combo[combo] = ({}, 0)
        ranks, total = by_combo[combo]
        rank = ranks.get(r.get(other))
        if rank is not None:
            r["scope_rank"], r["scope_total"] = rank, total


def _with_exploration(rows: list, offset: int, limit: int,
                      vocal_song_id: Optional[int], inst_song_id: Optional[int],
                      filters: dict) -> list:
    """One dock slot in `explore_every` shows an uncertain pair (readme §5.8):
    one the RULE rates at least as highly as the lowest row on this page and
    the learned model is least sure about (model_prob nearest 0.5), not yet
    judged and not already on the page. Each is labelled (`explore`,
    `explore_reason`, scorer "explore" in its pair events), so a verdict on it
    is the information the model is missing, and the model never starves
    itself of data. Inserted, never in place of a ranked row: the page still
    carries every row the order put there, and the next page's offset counts
    only those (frontend usePairDock). Nothing without an active model."""
    from config import current_int
    from matcher.learning import active_blender
    every = current_int("explore_every")
    rule_rows = [r for r in rows if r.get("score_rule") is not None
                 and (r.get("combo_type") or "vocal_over_instrumental")
                 == "vocal_over_instrumental"]
    if every < 2 or not rule_rows or active_blender() is None:
        return rows
    per_page = max(1, limit // (every - 1))
    floor = min(float(r["score_rule"]) for r in rule_rows)
    shown = {(r.get("vocal_song_id"), r.get("inst_song_id"),
              r.get("vocal_section_idx"), r.get("inst_section_idx")) for r in rows}
    try:
        pool = get_candidates_enriched(
            combo_type="vocal_over_instrumental", order="uncertain",
            vocal_song_id=vocal_song_id, inst_song_id=inst_song_id,
            rated="unrated", min_rule=floor, max_per_song=0, max_per_song_pair=1,
            limit=per_page * 3, offset=(offset // (every - 1)), **filters)
    except Exception:  # noqa: BLE001 — exploration is never worth a failed page
        logging.getLogger(__name__).warning("exploration pool failed", exc_info=True)
        return rows
    pool = [p for p in pool if (p.get("vocal_song_id"), p.get("inst_song_id"),
                                p.get("vocal_section_idx"), p.get("inst_section_idx"))
            not in shown][:per_page]
    if not pool:
        return rows
    pool = _with_reasons(_with_playback_terms(pool))
    for p in pool:
        p["explore"] = True
        p["scorer"] = "explore"
        prob = p.get("model_prob")
        p["explore_reason"] = (
            "Exploring: the rules rate this highly and your model is unsure"
            + (f" ({round(100 * float(prob))} %)" if prob is not None else "")
            + " — a rating here teaches it the most.")
    out, k = [], 0
    for r in rows:
        if k < len(pool) and (len(out) + 1) % every == 0:
            out.append(pool[k])
            k += 1
        out.append(r)
    while k < len(pool) and (len(out) + 1) % every == 0:
        out.append(pool[k])
        k += 1
    return out


def tune_base() -> dict:
    """The weights the stored totals were ranked with, and the learned
    model's share α — what the dock's Tune drawer re-ranks from
    (frontend/src/tune.js; readme §3). Match weights are the generic,
    normalised set; the client applies the vocal path's timbre → collision
    move itself, as config._for_combo does."""
    from config import current_float, current_match_weights
    from matcher.learning import active_blender
    blender = active_blender()
    return {"match": current_match_weights(),
            "section": current_float("section_weight"),
            "slot": current_float("slot_weight"),
            "effort": current_float("effort_weight"),
            "dropinBonus": current_float("dropin_bonus"),
            "alpha": blender.alpha if blender else 0.0}


@router.get("")
def list_candidates(combo_type: str = "", min_score: float = 0.0,
                    limit: int = 50, vocal_song_id: Optional[int] = None,
                    inst_song_id: Optional[int] = None,
                    max_per_song: int = 3,
                    genre: str = "", era: str = "", energy: str = "",
                    bpm_band: str = "", vocal_forward: bool = False,
                    max_effort: Optional[float] = None,
                    order: str = "easy",
                    adventure: float = 0.0,
                    search: str = "", offset: int = 0,
                    rated: str = "", key: str = "", key_tolerance: int = 1,
                    vocal_label: str = "", inst_label: str = "",
                    tier: str = "", dropin: Optional[bool] = None) -> dict:
    """The ranked list.

    max_per_song caps how often one song may appear (0 = uncapped) so a single
    well-placed vocal cannot own the page. genre / era / energy / bpm_band /
    vocal_forward compose, and all of them filter in SQL — narrowing a
    truncated 50 client-side would search the top of the list, not the library.
    """
    if combo_type and combo_type not in _COMBO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"combo_type must be one of {sorted(_COMBO_TYPES)}",
        )
    if max_per_song < 0:
        raise HTTPException(status_code=400,
                            detail="max_per_song must be 0 or greater")
    if order not in _ORDERS:
        raise HTTPException(status_code=400,
                            detail=f"order must be one of {sorted(_ORDERS)}")
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset must be 0 or greater")
    if not (0.0 <= adventure <= 1.0):
        raise HTTPException(status_code=400,
                            detail="adventure must be in [0, 1]")
    for value, allowed, name in ((era, ERA_BANDS, "era"),
                                 (energy, ENERGY_BANDS, "energy"),
                                 (bpm_band, BPM_BANDS, "bpm_band")):
        if value and value not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"{name} must be one of {sorted(allowed)}")
    if rated and rated not in RATED_FILTERS:
        raise HTTPException(status_code=400,
                            detail=f"rated must be one of {sorted(RATED_FILTERS)}")
    keepers = rated in ("rated", "loved")
    try:
        rows = get_candidates_enriched(
            combo_type=combo_type, min_score=min_score,
            limit=max(1, min(limit, 500)),
            vocal_song_id=vocal_song_id, inst_song_id=inst_song_id,
            # Your own keepers are listed whole: capping them would hide
            # pairs you rated, and every section pairing you judged.
            max_per_song=0 if keepers else max_per_song,
            max_per_song_pair=0 if keepers else 1,
            genre=genre, era=era, energy=energy, bpm_band=bpm_band,
            vocal_forward=vocal_forward, max_effort=max_effort, order=order,
            search=search[:100], offset=offset,
            rated=rated, key=key, key_tolerance=key_tolerance,
            vocal_label=vocal_label, inst_label=inst_label, tier=tier,
            dropin=dropin,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    rows = _with_reasons(_with_playback_terms(rows))
    if adventure > 0 and order in ("score", "easy"):
        rows = _reorder_by_surprise(rows, adventure)
    if order in ("easy", "score") and not rated and not search \
            and combo_type in ("", "vocal_over_instrumental") and dropin is None:
        rows = _with_exploration(
            rows, offset=offset, limit=max(1, min(limit, 500)),
            vocal_song_id=vocal_song_id, inst_song_id=inst_song_id,
            filters=dict(genre=genre, era=era, energy=energy, bpm_band=bpm_band,
                         vocal_forward=vocal_forward, max_effort=max_effort,
                         key=key, key_tolerance=key_tolerance,
                         vocal_label=vocal_label, inst_label=inst_label, tier=tier))
    _with_scope_rank(rows, vocal_song_id, inst_song_id)
    return {"count": len(rows), "candidates": rows,
            "max_per_song": max_per_song, "order": order,
            "adventure": adventure, "offset": offset, "tune": tune_base()}


# Find a match (readme §3): how far from the asked tempo still counts as it, how
# far a "close" suggestion may be, and how few exact matches bring those in.
SUGGEST_BPM_TOL = 5.0
SUGGEST_BPM_NEAR = 12.0
SUGGEST_ENOUGH = 6


@router.get("/suggest/options")
def suggest_options() -> dict:
    """What the Find a match page can offer from this library."""
    return brief_options()


@router.get("/suggest")
def suggest(genre: str = "", bpm: Optional[float] = None, energy: str = "",
            limit: int = 60) -> dict:
    """Mashups to try for a brief: a genre (on either song), a tempo and an
    energy (ENERGY_BANDS, the bed's), each optional. Vocal pairs with stems to
    hear and no verdict yet, in the dock's own order; a song appears twice at
    most.

    Under SUGGEST_ENOUGH matches the list goes on with close ones, which miss
    exactly ONE thing asked for, named in the row's `near`: "tempo" (within
    SUGGEST_BPM_NEAR), then "energy", then "genre". An exact match has
    `near` None; `exact` counts them."""
    if bpm is not None and not (30 <= bpm <= 300):
        raise HTTPException(status_code=400, detail="bpm must be in [30, 300]")
    if energy and energy not in ENERGY_BANDS:
        raise HTTPException(status_code=400,
                            detail=f"energy must be one of {sorted(ENERGY_BANDS)}")
    limit = max(1, min(limit, 100))
    genre = genre.strip()[:100]
    ids = songs_of_genre(genre) if genre else None

    def find(miss: Optional[str], n: int) -> list:
        tol = SUGGEST_BPM_NEAR if miss == "tempo" else SUGGEST_BPM_TOL
        band = "" if miss == "energy" else energy
        rows = get_candidates_enriched(
            combo_type="vocal_over_instrumental", order="easy", limit=n,
            max_per_song=2, energy=band,
            extra=brief_sql(None if miss == "genre" else ids,
                            None if bpm is None else (bpm - tol, bpm + tol),
                            driving=band == "high"))
        return [{**r, "near": miss} for r in rows]

    rows = find(None, limit)
    exact = len(rows)
    asked = [k for k, on in (("tempo", bpm is not None), ("energy", energy),
                             ("genre", genre)) if on]
    # Something else must still be asked for, or "close" means "anything".
    for miss in asked if len(asked) > 1 or asked == ["tempo"] else []:
        short = SUGGEST_ENOUGH - len(rows)
        if short <= 0:
            break
        have = {(r["vocal_song_id"], r["inst_song_id"]) for r in rows}
        rows += [r for r in find(miss, len(rows) + short)
                 if (r["vocal_song_id"], r["inst_song_id"]) not in have][:short]
    rows = _with_reasons(_with_playback_terms(rows))
    return {"candidates": rows, "exact": exact}


@router.get("/filters")
def filter_options(combo_type: str = "") -> dict:
    """Which filter values this library actually contains, so the chips only
    offer what will match something."""
    if combo_type and combo_type not in _COMBO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"combo_type must be one of {sorted(_COMBO_TYPES)}")
    return candidate_filter_options(combo_type=combo_type)


@router.get("/by-vocal")
def list_best_bed_per_vocal(limit: int = 50, per_vocal: int = 1,
                            min_score: float = 0.0,
                            combo_type: str = "vocal_over_instrumental") -> dict:
    """'The best bed for each of my vocals' — every acapella gets a turn,
    ordered by how good its best option is."""
    if combo_type not in _COMBO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"combo_type must be one of {sorted(_COMBO_TYPES)}")
    rows = best_bed_per_vocal(combo_type=combo_type,
                              per_vocal=max(1, min(per_vocal, 10)),
                              limit=max(1, min(limit, 500)),
                              min_score=min_score)
    rows = _enrich_like_listing(rows)
    return {"count": len(rows), "candidates": _with_playback_terms(rows)}


@router.get("/pairings")
def list_pairings(vocal_song_id: int, inst_song_id: int,
                  combo_type: str = "vocal_over_instrumental") -> dict:
    """Every stored section pairing of one (vocal, bed) song pair, best score
    first — what the dock's card steps through (‹ ● ○ ○ ›). The listing shows
    one card per song pair (max_per_song_pair=1); these are the rest of it.

    The same enriched query and the same playback terms as the listing, so each
    option's transpose, recipe, tier and compat are the ones its own card would
    print (§7). Hidden pairs still answer: the card is already on screen."""
    if combo_type not in _COMBO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"combo_type must be one of {sorted(_COMBO_TYPES)}")
    rows = get_candidates_enriched(
        combo_type=combo_type, pairs=[(vocal_song_id, inst_song_id)],
        max_per_song=0, max_per_song_pair=0, include_hidden=True, limit=50)
    rows = _with_reasons(_with_playback_terms(rows))
    return {"count": len(rows), "candidates": rows}


def _enrich_like_listing(rows: list) -> list:
    """The listing's joined columns (genre, year, plays, key confidence, the
    live section labels, the section's line) on by-vocal rows, through the one
    enriched query (models.candidates_for_pairs) — so a card reads the same
    fields whichever list it came from. Only vocal-over-bed rows are keyed that
    way; anything else, or a failure, keeps its plain row."""
    keys = [(r["vocal_song_id"], r["inst_song_id"],
             r.get("vocal_section_idx"), r.get("inst_section_idx"))
            for r in rows if r.get("combo_type") == "vocal_over_instrumental"]
    if not keys:
        return rows
    try:
        from database.models import candidates_for_pairs
        full = candidates_for_pairs(keys)
    except Exception:  # noqa: BLE001 — degrade, don't 500
        logging.getLogger(__name__).warning("could not enrich by-vocal rows",
                                            exc_info=True)
        return rows
    out = []
    for r in rows:
        e = full.get((r["vocal_song_id"], r["inst_song_id"],
                      r.get("vocal_section_idx"), r.get("inst_section_idx")))
        out.append({**r, **e, "bed_rank": r.get("bed_rank"),
                    "vocal_best_score": r.get("vocal_best_score")} if e else r)
    return out


class HiddenPair(BaseModel):
    vocal_song_id: int
    inst_song_id: int


@router.post("/hidden")
def hide_a_pair(body: HiddenPair) -> dict:
    """Stop showing this exact pairing. Outlives 'Score library' — unlike a
    verdict it is a display preference, not training data."""
    hide_pair(body.vocal_song_id, body.inst_song_id)
    return {"ok": True, **body.model_dump()}


@router.delete("/hidden")
def unhide_a_pair(vocal_song_id: int, inst_song_id: int) -> dict:
    unhide_pair(vocal_song_id, inst_song_id)
    return {"ok": True, "vocal_song_id": vocal_song_id,
            "inst_song_id": inst_song_id}


@router.post("/excluded/{song_id}")
def exclude_a_track(song_id: int) -> dict:
    """Drop a track out of Discover entirely, on either side of a pair."""
    exclude_track(song_id)
    return {"ok": True, "song_id": song_id}


@router.delete("/excluded/{song_id}")
def include_a_track(song_id: int) -> dict:
    include_track(song_id)
    return {"ok": True, "song_id": song_id}


@router.get("/hidden")
def list_suppressed() -> dict:
    """Everything currently hidden or excluded, so the user can undo it."""
    return list_hidden()


class PairVerdict(BaseModel):
    vocal_song_id: int
    inst_song_id: int
    # Either is enough. The dock sends a star, Studio's ✓/~/✗ sends a
    # verdict, and the model derives whichever is missing — see
    # database.models.RATING_TO_VERDICT.
    verdict: Optional[str] = None
    rating: Optional[int] = None
    vocal_section: Optional[int] = None
    inst_section: Optional[int] = None


class PairKey(BaseModel):
    """The four ids that identify a pair — never candidate.id, which a
    re-score invalidates. Same key as ux_pair_feedback_section."""
    vocal_song_id: int
    inst_song_id: int
    vocal_section: Optional[int] = None
    inst_section: Optional[int] = None


class ScorePairBody(BaseModel):
    vocal_song_id: int
    inst_song_id: int
    both_ways: bool = True


@router.post("/score-pair")
def score_pair_anyway(body: ScorePairBody) -> dict:
    """Score two named songs the library run left unpaired (outside the tempo
    or key gate) — "Score this pair anyway" on an empty A + B search. Rows are
    stored as scorer='forced' and come back as listing rows, recipe and
    warnings included; the next Score library run clears them."""
    from matcher.match import score_pair
    if body.vocal_song_id == body.inst_song_id:
        raise HTTPException(status_code=400, detail="pick two different songs")
    from database import models as _models
    db = _models.DB_PATH
    made = len(score_pair(body.vocal_song_id, body.inst_song_id, db_path=db))
    if body.both_ways:
        made += len(score_pair(body.inst_song_id, body.vocal_song_id, db_path=db))
    if not made:
        raise HTTPException(status_code=409,
                            detail="Nothing to score: one of the two has no analysed stems yet.")
    rows = []
    for v, i in ((body.vocal_song_id, body.inst_song_id), (body.inst_song_id, body.vocal_song_id)):
        if v != body.vocal_song_id and not body.both_ways:
            continue
        rows += list_candidates(vocal_song_id=v, inst_song_id=i, max_per_song=0,
                                limit=20)["candidates"]
    rows.sort(key=lambda r: -(r.get("score_total") or 0))
    return {"count": len(rows), "candidates": rows}


@router.post("/feedback")
def save_feedback(body: PairVerdict) -> dict:
    """Record the user's ✓/✗ on a pair from the ranked list.

    This is the highest-signal training data in the system — the user's own
    taste — so it lives in its own table and survives 'Score library', which
    truncates mashup_candidates. Re-judging a pair corrects it rather than
    adding a second, contradictory row.
    """
    if body.verdict is None and body.rating is None:
        raise HTTPException(status_code=400,
                            detail="one of verdict or rating is required")
    if body.verdict is not None and body.verdict not in VERDICTS:
        raise HTTPException(status_code=400,
                            detail=f"verdict must be one of {sorted(VERDICTS)}")
    if body.rating is not None and not 1 <= body.rating <= 5:
        raise HTTPException(status_code=400, detail="rating must be 1-5")
    upsert_pair_feedback(
        body.vocal_song_id, body.inst_song_id, body.verdict,
        vocal_section=body.vocal_section, inst_section=body.inst_section,
        rating=body.rating,
    )
    verdict = body.verdict or verdict_for_rating(body.rating)
    return {"ok": True, "vocal_song_id": body.vocal_song_id,
            "inst_song_id": body.inst_song_id, "verdict": verdict,
            "rating": body.rating}


@router.delete("/feedback")
def clear_feedback(body: PairKey) -> dict:
    """Forget a judgement — the dock's "click the star you already set".

    Deleting nothing answers 200 with deleted=0: clearing a pair that carries
    no judgement is the state the caller asked for, not an error, and the UI
    clears optimistically before it hears back.

    It removes the row, so the verdict goes with the star (see
    models.delete_pair_feedback). pair_feedback is otherwise append-and-correct
    only, and this is the one path that takes something away."""
    n = delete_pair_feedback(
        body.vocal_song_id, body.inst_song_id,
        vocal_section=body.vocal_section, inst_section=body.inst_section,
    )
    return {"ok": True, "deleted": n}


class PairReasons(PairKey):
    reasons: List[str] = []


@router.post("/feedback/reasons")
def save_feedback_reasons(body: PairReasons) -> dict:
    """Why a judged pair got its star (models.FEEDBACK_REASONS). A reason is
    about a verdict, so a pair with none answers 404 rather than inventing one."""
    try:
        n = set_pair_feedback_reasons(
            body.vocal_song_id, body.inst_song_id, body.vocal_section,
            body.inst_section, body.reasons)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not n:
        raise HTTPException(status_code=404,
                            detail="rate the pair first — a reason explains a rating")
    return {"ok": True, "reasons": list(dict.fromkeys(body.reasons))}


@router.get("/feedback/reasons")
def feedback_reason_vocabulary() -> dict:
    """The reason keys and which ratings they explain (good / bad)."""
    return {"reasons": FEEDBACK_REASONS}


@router.get("/term-report")
def term_report_route() -> dict:
    """Does each scored term agree with your ratings? (matcher/term_report.py)
    Read-only evidence for the Tuning panel: AUC of loved vs rejected pairs,
    Spearman against the stars, and each reason chip against the term it
    should move. Nothing is re-weighted here."""
    from config import current_float, current_match_weights, current_section_weights
    from matcher.term_report import term_report
    conn = get_conn()
    try:
        cands = [dict(r) for r in conn.execute(
            """SELECT mc.* FROM mashup_candidates mc
               WHERE mc.combo_type = 'vocal_over_instrumental'
                 AND EXISTS (SELECT 1 FROM pair_feedback f
                             WHERE f.vocal_song_id = mc.vocal_song_id
                               AND f.inst_song_id = mc.inst_song_id)""").fetchall()]
    finally:
        conn.close()
    return term_report(get_pair_feedback(), cands,
                       section_weights=current_section_weights(),
                       match_weights=current_match_weights("vocal_over_instrumental"),
                       slot_weight=current_float("slot_weight"))


@router.get("/feedback")
def list_feedback(verdict: str = "") -> dict:
    """Every judgment so far, so the ranked list can render ✓/✗ on reload."""
    if verdict and verdict not in VERDICTS:
        raise HTTPException(status_code=400,
                            detail=f"verdict must be one of {sorted(VERDICTS)}")
    rows = get_pair_feedback(verdict=verdict)
    return {"count": len(rows), "feedback": rows}


@router.get("/plan")
def get_plan(vocal_id: int, inst_id: int,
             vocal_section: Optional[int] = None,
             inst_section: Optional[int] = None) -> dict:
    plan = build_mashup_plan(vocal_id, inst_id, vocal_section_idx=vocal_section,
                             inst_section_idx=inst_section)
    if plan is None:
        raise HTTPException(status_code=404, detail="song not found")
    return plan


# ── Batch FL session export (B.3) ─────────────────────────────────────────────

class BatchPair(BaseModel):
    vocal_song_id: int
    inst_song_id: int
    vocal_section_idx: Optional[int] = None
    inst_section_idx: Optional[int] = None
    lanes: Optional[list] = None


class BatchSessionRequest(BaseModel):
    """Export the top N of the *currently filtered* list.

    The filters are passed through rather than a list of ids so the export
    matches what the user is looking at — including the diversity cap, which is
    applied in Python after the SQL and so cannot be reproduced client-side.
    """
    top_n: int = 10
    combo_type: str = "vocal_over_instrumental"
    min_score: float = 0.0
    max_per_song: int = 3
    max_effort: Optional[float] = None
    genre: str = ""
    era: str = ""
    energy: str = ""
    bpm_band: str = ""
    vocal_forward: bool = False
    search: str = ""
    # Exactly these pairs instead of the filtered top N — each with its section
    # pairing and, optionally, its Studio lane state (api/routes/studio.py
    # LaneState). A set's mashups, or what Studio has open.
    pairs: Optional[List[BatchPair]] = None


@router.post("/session/batch")
def queue_session_batch(req: BatchSessionRequest,
                        background: BackgroundTasks) -> dict:
    from api.workers import session_worker
    from render.session import MAX_SESSIONS

    if req.combo_type not in _COMBO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"combo_type must be one of {sorted(_COMBO_TYPES)}")
    top_n = max(1, min(req.top_n, MAX_SESSIONS))

    if req.pairs is not None:
        from pydantic import ValidationError
        from api.routes.studio import LaneState, lanes_payload
        if not req.pairs:
            raise HTTPException(status_code=400, detail="pairs is empty")
        pairs = []
        for p in req.pairs[:MAX_SESSIONS]:
            try:
                lanes = lanes_payload([LaneState.model_validate(x)
                                       for x in (p.lanes or [])])
            except ValidationError as exc:
                raise HTTPException(status_code=400,
                                    detail=f"bad lane state: {exc.errors()[0]['msg']}")
            pair = {"vocal_song_id": p.vocal_song_id, "inst_song_id": p.inst_song_id,
                    "vocal_section_idx": p.vocal_section_idx,
                    "inst_section_idx": p.inst_section_idx}
            if lanes:
                pair["lanes"] = lanes
            pairs.append(pair)
        job_id = jobs.new_job(kind="session",
                              message=f"Queued {len(pairs)} FL session exports")
        background.add_task(session_worker.run_batch, job_id, pairs)
        return {"job_id": job_id, "pair_count": len(pairs),
                "archive_url": f"/api/studio/session/{job_id}/archive"}

    rows = get_candidates_enriched(
        combo_type=req.combo_type, min_score=req.min_score, limit=top_n,
        max_per_song=req.max_per_song, genre=req.genre, era=req.era,
        energy=req.energy, bpm_band=req.bpm_band,
        vocal_forward=req.vocal_forward, max_effort=req.max_effort,
        search=req.search[:100],
    )
    if not rows:
        raise HTTPException(status_code=404,
                            detail="no candidates match those filters")

    # The section pairing each row IS — exporting only the song ids let the
    # plan pick its own sections, so the folder need not hold the listed pair.
    pairs = [{"vocal_song_id": r["vocal_song_id"],
              "inst_song_id": r["inst_song_id"],
              "vocal_section_idx": r.get("vocal_section_idx"),
              "inst_section_idx": r.get("inst_section_idx")} for r in rows]
    job_id = jobs.new_job(kind="session",
                          message=f"Queued {len(pairs)} FL session exports")
    background.add_task(session_worker.run_batch, job_id, pairs)
    return {"job_id": job_id, "pair_count": len(pairs),
            "archive_url": f"/api/studio/session/{job_id}/archive"}


# ── Why a row ranks where it does (Phase F.3) ────────────────────────────────

# Feature name → what it means on a row. Without this the chips would read
# "bed_residual_vocal", which explains nothing to the person judging the pair.
_REASON_LABELS = {
    "bpm_score": "tempo agrees", "key_score": "keys agree",
    "energy_score": "levels sit right", "timbre_score": "similar production",
    "collision_score": "leaves room for the vocal",
    "bed_residual_vocal": "bed has a residual lead",
    "band_overlap_low": "low ends overlap", "band_overlap_mid": "mids overlap",
    "band_overlap_high": "top ends overlap",
    "duration_fit": "sections cover each other",
    "top_section_vocal_presence": "vocal is forward in its section",
    "hook_energy_delta": "energy gap between the sections",
    "stretch_cost": "needs a time-stretch", "pitch_cost": "needs a transpose",
    "tempo_fold_cost": "half/double-time", "grid_cost": "weak beat grid",
    "key_certainty_cost": "key is uncertain",
    "downbeat_cost": "unsure bar 1",
    "abs_semitone_shift": "transpose distance",
    "camelot_distance": "key distance", "bpm_min_diff": "tempo distance",
    "surprise_genre": "cross-genre", "surprise_era": "cross-era",
    "surprise_timbre": "different sound world",
}


def _with_reasons(rows: list) -> list:
    """Attach the top contributing features to each model-scored row.

    Without a "why", you cannot tell a well-ranked list from a plausible-looking
    one — and you will not trust it enough to skip auditioning. Silently a no-op
    on the heuristic path and whenever the model shape exposes no usable
    coefficients: a fabricated explanation is worse than none.
    """
    if not rows or not any(r.get("scorer") == "model" for r in rows):
        return rows
    try:
        from database.models import (
            FEATURES_SCORING_COLUMNS as cols, get_all_features, get_sections,
        )
        from matcher.features import pair_features
        from matcher.match import _with_full_bpm, get_library_stats
        from matcher.model_scorer import feature_contributions, load_active_model
        bundle = load_active_model()
        if not bundle:
            return rows
        stats = get_library_stats()
        full = {f["song_id"]: f
                for f in get_all_features(stem_type="full", columns=cols)}
        vocals = {f["song_id"]: _with_full_bpm(f, full)
                  for f in get_all_features(stem_type="vocals", columns=cols)}
        inst = {f["song_id"]: _with_full_bpm(f, full)
                for f in get_all_features(stem_type="instrumental", columns=cols)}
        sec_cache: dict = {}

        def sections(sid):
            if sid not in sec_cache:
                sec_cache[sid] = get_sections(sid)
            return sec_cache[sid]

        for r in rows:
            if r.get("scorer") != "model":
                continue
            top, bed = vocals.get(r["vocal_song_id"]), inst.get(r["inst_song_id"])
            if not top or not bed:
                continue
            feats = pair_features(top, bed, sections(r["vocal_song_id"]),
                                  sections(r["inst_song_id"]), stats,
                                  top_section_idx=r.get("vocal_section_idx"),
                                  bed_section_idx=r.get("inst_section_idx"))
            r["reasons"] = [
                {**c, "label": _REASON_LABELS.get(c["feature"], c["feature"])}
                for c in feature_contributions(feats, bundle)
            ]
    except Exception:  # noqa: BLE001 — an explanation is a nicety, never a 500
        import logging
        logging.getLogger(__name__).warning("reasons failed", exc_info=True)
    return rows


def _reorder_by_surprise(rows: list, adventure: float) -> list:
    """Trade compatibility against contrast, under the user's control (F.4).

    Every sub-score rewards sameness, so the top of the list drifts towards the
    safest possible output: same genre, same era, same production. This blends
    a surprise term back in — cross-genre, cross-era distance — but ONLY as a
    reordering of pairs that already cleared every technical gate. It cannot
    surface a pair that does not fit; it decides which of the fitting ones you
    see first.
    """
    from matcher.features import surprise_terms

    for r in rows:
        s = surprise_terms(
            {"genre": r.get("vocal_genre"), "release_year": r.get("vocal_year")},
            {"genre": r.get("inst_genre"), "release_year": r.get("inst_year")})
        # Timbre distance is already on the row as its similarity score.
        surprise = (s["surprise_genre"] + s["surprise_era"]
                    + (1.0 - (r.get("score_timbre") or 0.5))) / 3.0
        r["surprise"] = round(float(surprise), 4)
        r["_rank"] = ((1.0 - adventure) * (r.get("score_total") or 0.0)
                      + adventure * surprise)
    rows.sort(key=lambda r: r.pop("_rank", 0.0), reverse=True)
    return rows


# ── Notes on a pair, and plain exports of pairs ─────────────────────────────

class PairNoteBody(BaseModel):
    vocal_song_id: int
    inst_song_id: int
    vocal_section: Optional[int] = None
    inst_section: Optional[int] = None
    note: str = ""


@router.get("/notes")
def pair_notes() -> dict:
    from database.models import get_pair_notes
    return {"notes": get_pair_notes()}


@router.post("/notes")
def save_pair_note(body: PairNoteBody) -> dict:
    """Write a note on a pair ('opener', 'needs a riser'); an empty note
    deletes it. Notes are never training data."""
    from database.models import set_pair_note
    set_pair_note(body.vocal_song_id, body.inst_song_id, body.vocal_section,
                  body.inst_section, body.note)
    return {"ok": True}


class PairKey(BaseModel):
    vocal_song_id: int
    inst_song_id: int
    vocal_section: Optional[int] = None
    inst_section: Optional[int] = None


class PairExportBody(BaseModel):
    pairs: List[PairKey]
    format: str = "csv"
    name: str = "pairs"
    base: Optional[str] = None


@router.post("/export")
def export_pairs(body: PairExportBody):
    """The pairs the dock (or ★ Keepers) is showing, as CSV / cue sheet /
    rekordbox XML / Serato crate / Traktor NML (render/exports.py)."""
    if body.format not in ("csv", "cue", "rekordbox", "serato", "traktor"):
        raise HTTPException(status_code=400,
                            detail="format must be csv, cue, rekordbox, serato or traktor")
    from database.models import candidate_for_pair, get_pair_notes
    notes = {(n["vocal_song_id"], n["inst_song_id"], n["vocal_section"],
              n["inst_section"]): n["note"] for n in get_pair_notes()}
    items = []
    for p in body.pairs[:200]:
        row = candidate_for_pair(p.vocal_song_id, p.inst_song_id,
                                 p.vocal_section, p.inst_section)
        if row:
            row["note"] = notes.get((p.vocal_song_id, p.inst_song_id,
                                     p.vocal_section, p.inst_section), "")
            items.append(row)
    if not items:
        raise HTTPException(status_code=404, detail="none of those pairs are scored")
    return export_response(items, body.format, body.name, body.base)


_UNSAFE = re.compile(r"[^A-Za-z0-9 _.-]+")


def export_response(items: list, format: str, name: str, base: Optional[str] = None):
    """One pair list as a downloadable file in `format`."""
    import config
    from fastapi.responses import PlainTextResponse, Response
    from render.exports import (cue_sheet, library_resolver, pairs_csv, rekordbox_xml,
                                serato_crate, traktor_nml)
    stem = _UNSAFE.sub("_", name).strip("_ ") or "pairs"

    def attach(body: str, ext: str, media: str, extra: Optional[dict] = None):
        headers = {"Content-Disposition": f'attachment; filename="{stem}.{ext}"'}
        headers.update(extra or {})
        return PlainTextResponse(body, media_type=media, headers=headers)

    if format == "csv":
        return attach(pairs_csv(items), "csv", "text/csv")
    if format == "cue":
        return attach(cue_sheet(items, name), "txt", "text/plain")
    if format == "serato":
        out = serato_crate(items, library_resolver(), base=base, root=str(config.AUDIO_DIR))
        return Response(out["data"], media_type="application/octet-stream", headers={
            "Content-Disposition": f'attachment; filename="{stem}.crate"',
            "X-Skipped-Tracks": str(out["skipped"])})
    if format == "traktor":
        out = traktor_nml(items, name, library_resolver(), base=base, root=str(config.AUDIO_DIR))
        return attach(out["xml"], "nml", "application/xml",
                      {"X-Skipped-Tracks": str(out["skipped"])})
    out = rekordbox_xml(items, name, library_resolver(), base=base,
                        root=str(config.AUDIO_DIR))
    return attach(out["xml"], "xml", "application/xml",
                  {"X-Skipped-Tracks": str(out["skipped"])})
