"""Settings endpoints: first-run wizard + settings readout.

GET  /api/settings                — resolved values, their provenance, and the
                                    `configured` flag that gates the Setup Wizard
POST /api/settings                — persist audio_root / db_path / pipeline_workers
                                    to settings.json (config.save_settings). Also
                                    firecrawl_api_key, which is read live and is
                                    reported back as presence only
POST /api/settings/validate-path  — dry-run a proposed library folder before saving

Note: config.py binds its constants at import time, so a saved change takes
full effect on the next server start. The response says so explicitly rather
than pretending it was applied live.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import config

router = APIRouter()


def _provenance_live() -> dict:
    """config.CONFIGURED binds at import, but the wizard saves settings.json and
    reloads the page without restarting the server — re-read the file so the
    `configured` gate lifts immediately instead of trapping the user in the
    wizard until a restart."""
    prov = config.settings_provenance()
    if not prov.get("configured"):
        try:
            import json
            p = config.settings_path()
            saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except (OSError, ValueError):
            saved = {}
        if saved.get("audio_root"):
            prov["configured"] = True
    return prov


@router.get("")
def get_settings() -> dict:
    return _provenance_live()


class ValidatePathRequest(BaseModel):
    path: str


@router.get("/storage")
def get_storage() -> dict:
    """What the library keeps on disk per kind and per track
    (database/storage.py), and what keep_analysis_stems = off would free:
    the drums / bass / other of every track allin1 already refined."""
    from database.storage import storage_report
    return storage_report()


@router.post("/storage/prune")
def prune_storage() -> dict:
    """Delete the drums / bass / other of the tracks allin1 already refined
    (keep_analysis_stems = off, applied now). A job; the vocals and
    instrumental are never touched."""
    import threading

    from api import jobs
    from database.storage import prune_analysis_stems
    job_id = jobs.new_job(kind="storage", message="Deleting analysis stems")

    def _run():
        try:
            jobs.update(job_id, status="running")
            out = prune_analysis_stems(
                progress=lambda pct, msg: jobs.update(job_id, progress=pct, message=msg))
            jobs.done(job_id, out)
        except Exception as exc:  # noqa: BLE001
            jobs.fail(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, name="prune-stems", daemon=True).start()
    return {"job_id": job_id}


@router.post("/validate-path")
def validate_path(req: ValidatePathRequest) -> dict:
    """Check a proposed audio-library folder: expandable, absolute-able,
    creatable, and writable. Never creates anything permanent — a probe file
    is written and removed."""
    raw = (req.path or "").strip()
    if not raw:
        return {"ok": False, "reason": "Path is empty."}

    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        return {"ok": False, "reason": "Use an absolute path (e.g. /Users/you/Music/mashups).",
                "resolved": str(p)}

    exists = p.exists()
    if exists and not p.is_dir():
        return {"ok": False, "reason": "That path exists but is a file, not a folder.",
                "resolved": str(p)}

    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".mashup-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return {"ok": False, "reason": f"Folder is not writable: {exc}", "resolved": str(p)}

    return {"ok": True, "resolved": str(p), "existed": exists}


class NewLibraryRequest(BaseModel):
    path: str
    force: bool = False  # allow reusing a folder that already has a mashup.db


@router.post("/new-library")
def new_library(req: NewLibraryRequest) -> dict:
    """Create a fresh, empty music library at `path` and make it active.

    Materializes an empty SQLite schema at <path>/mashup.db and the audio
    subfolders under <path>/audio, then persists db_path/audio_root/data_dir to
    settings.json. Because config.py binds its path constants at import, the new
    library only becomes live on the next server start — the response says so.
    """
    raw = (req.path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="path is empty")

    root = Path(os.path.expanduser(raw))
    if not root.is_absolute():
        raise HTTPException(status_code=400,
                            detail="Use an absolute path (e.g. C:\\Music\\mashups).")
    if root.exists() and not root.is_dir():
        raise HTTPException(status_code=400,
                            detail="That path exists but is a file, not a folder.")

    db_path = root / "mashup.db"
    audio_root = root / "audio"

    if db_path.exists() and not req.force:
        raise HTTPException(
            status_code=409,
            detail=f"A database already exists at {db_path}. Pass force to reuse this folder.")

    # Create folders + probe writability before touching anything permanent.
    try:
        root.mkdir(parents=True, exist_ok=True)
        for sub in ("full_song", "stems", "previews"):
            (audio_root / sub).mkdir(parents=True, exist_ok=True)
        probe = root / ".mashup-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Folder is not writable: {exc}")

    # Materialize an empty schema in the new DB file (idempotent if it exists).
    try:
        from database.models import init_db
        init_db(db_path=db_path)
    except Exception as exc:  # pragma: no cover - surfaced to the user
        raise HTTPException(status_code=500,
                            detail=f"Could not create the database: {exc}")

    config.save_settings({
        "db_path": str(db_path),
        "audio_root": str(audio_root),
        "data_dir": str(root),
    })

    return {
        "created": True,
        "db_path": str(db_path),
        "audio_root": str(audio_root),
        "restart_required": True,
        "settings": _provenance_live(),
    }


class SaveSettingsRequest(BaseModel):
    audio_root: Optional[str] = None
    db_path: Optional[str] = None
    pipeline_workers: Optional[int] = None
    # Scoring knobs — all live-read, so saving one applies to the next re-score
    # rather than the next restart.
    effort_weight: Optional[float] = None
    section_weight: Optional[float] = None
    stem_quality_min: Optional[float] = None
    bpm_max_diff: Optional[float] = None
    key_min_score: Optional[float] = None
    max_section_pairs: Optional[int] = None
    match_weights: Optional[dict] = None
    # The six section-fit weights. Reported by GET since P2.3 but never
    # writable, so the only way to move them was editing config.SECTION_WEIGHTS
    # and restarting — for the one set of knobs whose whole point is that you
    # measure, adjust and re-score.
    section_weights: Optional[dict] = None
    # Live-read (config.current_firecrawl_api_key). Written by the Mixes tab when
    # a 1001tracklists import 501s; GET reports presence only, never the value.
    firecrawl_api_key: Optional[str] = None
    # The Essentia analyser (readme §5.4). All live-read.
    essentia_key_profile: Optional[str] = None
    essentia_rhythm_method: Optional[str] = None
    analysis_cache: Optional[bool] = None
    # allin1 (readme §5.5). All live-read.
    allin1_device: Optional[str] = None          # cpu | cuda | mps
    allin1_model: Optional[str] = None           # harmonix-all | harmonix-fold0..7
    keep_analysis_stems: Optional[bool] = None
    timing_tol_ms: Optional[float] = None
    timing_weight: Optional[float] = None
    slot_weight: Optional[float] = None
    dropin_bonus: Optional[float] = None
    phrase_gap_secs: Optional[float] = None
    allin1_max_secs: Optional[float] = None
    demucs_overlap: Optional[float] = None
    # The learning loop (readme §5.8). All live-read.
    learn_k: Optional[float] = None
    learn_alpha_max: Optional[float] = None
    weak_w_build: Optional[float] = None
    weak_w_loop: Optional[float] = None
    loop_positive_secs: Optional[float] = None
    weak_w_skip: Optional[float] = None
    weak_w_hide: Optional[float] = None
    weak_w_shown: Optional[float] = None
    retrain_min_strong: Optional[int] = None
    retrain_min_weak: Optional[int] = None
    hook_warm_top_n: Optional[int] = None
    explore_every: Optional[int] = None
    auto_retrain: Optional[bool] = None


def _checked_weights(raw: dict, keys, name: str) -> dict:
    """Validate one weight dict. Shared by match_weights and section_weights so
    the two cannot drift into disagreeing about what a valid weight set is.

    Weights are stored exactly as given — both readers (current_match_weights,
    current_section_weights) normalise, so a user dragging sliders never has to
    make them sum to 1. All-zero is rejected rather than normalised, because
    that would divide by zero and silently fall back to the defaults.
    """
    unknown = set(raw) - set(keys)
    if unknown:
        raise HTTPException(status_code=400,
                            detail=f"unknown weight(s): {sorted(unknown)}")
    try:
        weights = {k: float(v) for k, v in raw.items()}
    except (TypeError, ValueError):
        raise HTTPException(status_code=400,
                            detail=f"{name} values must be numbers")
    if any(v < 0 for v in weights.values()):
        raise HTTPException(status_code=400,
                            detail=f"{name} cannot be negative")
    if sum(weights.values()) <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"at least one {name.replace('_', ' ').rstrip('s')} must be "
                   "above zero")
    return weights


@router.post("")
def save_settings(req: SaveSettingsRequest) -> dict:
    fields = req.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(status_code=400, detail="nothing to save")
    if req.pipeline_workers is not None and req.pipeline_workers < 1:
        raise HTTPException(status_code=400, detail="pipeline_workers must be >= 1")

    new: dict = {}
    if req.audio_root:
        new["audio_root"] = str(Path(os.path.expanduser(req.audio_root)))
    if req.db_path:
        new["db_path"] = str(Path(os.path.expanduser(req.db_path)))
    if req.pipeline_workers is not None:
        new["pipeline_workers"] = str(req.pipeline_workers)

    for name, allowed in (("essentia_key_profile", config.ESSENTIA_KEY_PROFILES),
                          ("essentia_rhythm_method", config.ESSENTIA_RHYTHM_METHODS)):
        value = getattr(req, name)
        if value is not None:
            if value not in allowed:
                raise HTTPException(status_code=400,
                                    detail=f"{name} must be one of {', '.join(allowed)}")
            new[name] = value
    for name, allowed in (("allin1_device", config.ALLIN1_DEVICES),
                          ("allin1_model", config.ALLIN1_MODELS)):
        value = getattr(req, name)
        if value is not None:
            if value not in allowed:
                raise HTTPException(status_code=400,
                                    detail=f"{name} must be one of {', '.join(allowed)}")
            new[name] = value
    if req.keep_analysis_stems is not None:
        new["keep_analysis_stems"] = True if req.keep_analysis_stems else "off"
    if req.analysis_cache is not None:
        # save_settings drops falsy values, so False is stored as the string
        # the reader understands.
        new["analysis_cache"] = True if req.analysis_cache else "off"

    for name in ("effort_weight", "section_weight", "stem_quality_min",
                 "bpm_max_diff", "key_min_score",
                 "timing_tol_ms", "timing_weight", "slot_weight",
                 "dropin_bonus", "phrase_gap_secs",
                 "allin1_max_secs", "demucs_overlap",
                 "learn_k", "learn_alpha_max", "weak_w_build", "weak_w_loop",
                 "loop_positive_secs", "weak_w_skip", "weak_w_hide", "weak_w_shown"):
        value = getattr(req, name)
        if value is not None:
            lo, hi = config._TUNABLE_FLOATS[name][2:]
            if not (lo <= value <= hi):
                raise HTTPException(status_code=400,
                                    detail=f"{name} must be between {lo} and {hi}")
            new[name] = float(value)
    for name in ("retrain_min_strong", "retrain_min_weak", "explore_every",
                 "hook_warm_top_n"):
        value = getattr(req, name)
        if value is not None:
            lo, hi = config._TUNABLE_INTS[name][2:]
            if not (lo <= value <= hi):
                raise HTTPException(status_code=400,
                                    detail=f"{name} must be {lo}-{hi}")
            # save_settings keeps 0 (it drops only None and "").
            new[name] = int(value)
    if req.auto_retrain is not None:
        new["auto_retrain"] = True if req.auto_retrain else "off"
    if req.max_section_pairs is not None:
        lo, hi = config._TUNABLE_INTS["max_section_pairs"][2:]
        if not (lo <= req.max_section_pairs <= hi):
            raise HTTPException(status_code=400,
                                detail=f"max_section_pairs must be {lo}-{hi}")
        new["max_section_pairs"] = int(req.max_section_pairs)
    if req.match_weights is not None:
        # Stored as given; current_match_weights normalises on read, so the
        # sliders do not have to add up to 1.
        new["match_weights"] = _checked_weights(
            req.match_weights, config._WEIGHT_KEYS, "match_weights")

    if req.section_weights is not None:
        new["section_weights"] = _checked_weights(
            req.section_weights, config._SECTION_WEIGHT_KEYS, "section_weights")

    if req.firecrawl_api_key is not None:
        key = req.firecrawl_api_key.strip()
        # Never echo the key in an error — it would land in the browser.
        if not key or any(c.isspace() for c in key):
            raise HTTPException(status_code=400,
                                detail="firecrawl_api_key must be one token with no spaces")
        if config.current_firecrawl_key_source() == "env":
            raise HTTPException(
                status_code=400,
                detail="FIRECRAWL_API_KEY is set in the environment (.env), which "
                       "overrides a saved key — change it there.")
        new["firecrawl_api_key"] = key

    path = config.save_settings(new)

    # Best-effort: create the newly chosen library folders right away so the
    # wizard's "done" state is real even before the restart.
    if "audio_root" in new:
        root = Path(new["audio_root"])
        try:
            for sub in ("full_song", "stems", "previews"):
                (root / sub).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    return {
        "saved": True,
        "settings_path": str(path),
        # Paths and worker counts bind at import; everything else is re-read
        # on use.
        "restart_required": any(
            k in new for k in ("audio_root", "db_path", "pipeline_workers")),
        "saved_keys": sorted(new),
        "settings": _provenance_live(),
    }
