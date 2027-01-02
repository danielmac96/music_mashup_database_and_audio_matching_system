"""Track endpoints: list, queue download/separate, stream audio."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from database.models import (
    delete_song, get_all_features, get_all_songs, get_conn, get_features_for_song,
    mark_pairs_input,
    get_sections, resolve_audio_path, update_features_manual, update_hook,
    update_song_url,
)
from ingest.sources import classify_url, normalize_url

from api import jobs, queue_runner
from config import PRIORITY_USER
from api.workers import (
    analysis_worker, download_worker, reverify_worker, stems_worker, structure_worker,
)

log = logging.getLogger(__name__)
router = APIRouter()

# Four-stem separation (Phase D) adds drums/bass/other. They exist only for
# tracks separated in four-stem mode; the audio route 404s otherwise.
_STEM_TYPES = {"full", "vocals", "instrumental", "drums", "bass", "other"}
_KEY_NAMES = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}
_MODES = {"major", "minor"}
_AUDIO_MEDIA = {
    "full": "audio/mpeg",
    "vocals": "audio/wav",
    "instrumental": "audio/wav",
}


# Whitelist of feature columns the UI is allowed to see. A column missing from
# here is silently undefined in the browser, so anything the frontend reads must
# be listed — key_confidence drives the ⚠ key chip, beat_phase the bar lines.
_FEATURE_FIELDS = ("bpm", "key", "mode", "camelot", "energy", "loudness_rms",
                   "bpm_confidence", "key_confidence", "beat_phase",
                   "spectral_centroid", "spectral_rolloff",
                   "zero_crossing_rate",
                   # Analysis overhaul phase 2: who filled the row, and the
                   # Essentia-only scalars (NULL under the librosa analyser).
                   "analyzer", "key_strength", "tuning_hz", "lufs", "lra",
                   "true_peak", "replay_gain", "dynamic_complexity",
                   "danceability", "onset_rate", "dissonance")

# Analysis is organised into independent metric steps (analysis/analyze.py
# runs each in isolation so one failing measurement doesn't blank out the
# others). This maps each step to the row field(s) that prove it ran, so the
# UI can show a per-stem availability checklist without shipping the raw
# arrays (mfcc/beat_times/waveform_rms) over the wire.
def _step_availability(row: dict) -> dict:
    return {
        "tempo":    row.get("bpm") is not None,
        "key":      row.get("key") is not None and row.get("mode") is not None,
        "dynamics": row.get("loudness_rms") is not None and row.get("energy") is not None,
        "timbre":   bool(row.get("mfcc")) and row.get("spectral_centroid") is not None,
        "waveform": bool(row.get("has_waveform")),
    }

# Below this, vocal-stem beat tracking is too unreliable (vocals aren't
# percussive) to trust for tempo/beat-grid display — fall back to the
# full-mix grid for that stem instead.
VOCAL_BEAT_CONFIDENCE_MIN = 0.35


def _stems_by_song() -> dict[int, dict[str, str]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT song_id, stem_type, file_path, separator FROM stems").fetchall()
    conn.close()
    out: dict[int, dict[str, str]] = {}
    separators: dict[int, str] = {}
    for r in rows:
        out.setdefault(r["song_id"], {})[r["stem_type"]] = r["file_path"]
        if r["separator"] and r["stem_type"] != "full":
            separators[r["song_id"]] = r["separator"]
    for sid, tag in separators.items():
        out[sid]["__separator__"] = tag
    return out


def _raw_features_by_song(stem_type: str) -> dict[int, dict]:
    """Every column of each song's features row for one stem, by song id, plus
    ``has_waveform``. The waveform envelope itself lives in `feature_arrays`
    (database/arrays.py) and is not loaded here — the list only needs to know
    whether one was measured, which is one index-only query for the library."""
    from database import arrays
    out = {f["song_id"]: f for f in get_all_features(stem_type=stem_type)
           if f.get("song_id") is not None}
    conn = get_conn()
    try:
        have = arrays.song_ids_with(conn, stem_type, "waveform_rms")
    finally:
        conn.close()
    for sid, f in out.items():
        f["has_waveform"] = sid in have
    return out


def _features_by_song(stem_type: str, raw: Optional[dict] = None) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for sid, f in (raw if raw is not None else _raw_features_by_song(stem_type)).items():
        feats = {k: f.get(k) for k in _FEATURE_FIELDS}
        feats["metrics"] = _step_availability(f)
        out[sid] = feats
    return out


def _section_counts_by_song() -> dict[int, dict]:
    """Per song: how many sections, and how they break down by class.

    The class tally rides along on the count query the list already ran, so the
    library can be filtered by "is this a vocal or a bed" without a request per
    track. section_class is 'vocal' | 'instrumental' | 'mixed' | 'unknown', and
    unknown means the stem was never measured — NOT that the section is quiet,
    which is why it is reported rather than folded into one of the others.
    """
    conn = get_conn()
    rows = conn.execute(
        "SELECT song_id, COALESCE(section_class, 'unknown') AS cls, "
        "       COUNT(*) AS n "
        "FROM sections GROUP BY song_id, cls"
    ).fetchall()
    conn.close()
    out: dict[int, dict] = {}
    for r in rows:
        e = out.setdefault(r["song_id"], {"count": 0, "classes": {}})
        e["count"] += r["n"]
        e["classes"][r["cls"]] = r["n"]
    return out


_PAIR_SUMMARY: dict = {}            # the one library's: (path, state) -> summary


def _pair_summary(conn) -> tuple[list, dict]:
    """Every vocal-over-bed total, sorted, and per song and side (partners, best
    total). Kept until the pairs themselves change: sorting a few hundred
    thousand scores was nearly all of rebuilding the Library payload, and most
    writes (a play logged, a star) move no pair."""
    from database import models
    key = (str(models.DB_PATH), models.candidates_state(conn))
    hit = _PAIR_SUMMARY.get(key)
    if hit is None:
        scores = sorted(r[0] for r in conn.execute(
            "SELECT score_total FROM mashup_candidates "
            "WHERE combo_type='vocal_over_instrumental' AND score_total IS NOT NULL"))
        sides = {}
        for side, other in (("vocal", "inst"), ("inst", "vocal")):
            for r in conn.execute(
                    f"SELECT {side}_song_id AS sid, COUNT(DISTINCT {other}_song_id) AS n, "
                    f"       MAX(score_total) AS best FROM mashup_candidates "
                    f"WHERE combo_type='vocal_over_instrumental' GROUP BY {side}_song_id"):
                sides[(r["sid"], side)] = (r["n"], r["best"])
        hit = (scores, sides)
        _PAIR_SUMMARY.clear()
        _PAIR_SUMMARY[key] = hit
    return hit


def _mash_summary_by_song() -> tuple[dict, dict]:
    """Per song, what the library knows about it AS MASHUP MATERIAL, from the
    whole of mashup_candidates (not the truncated ranked list): how many
    distinct partners it has as the vocal and as the bed, its best pairing's
    library percentile, and how much of it is sung. Plus each track's section
    shape — label, span, energy, vocal presence — for the Library's row
    thumbnail, so the shape of a record is visible without opening it."""
    import bisect
    conn = get_conn()
    try:
        scores, sides = _pair_summary(conn)
        sections = conn.execute(
            "SELECT song_id, start_sec, end_sec, label, energy, vocal_presence, "
            "       vocal_activity, section_class, provisional "
            "FROM sections ORDER BY song_id, section_index").fetchall()
    finally:
        conn.close()
    pct = (lambda x: round(bisect.bisect_right(scores, x) / len(scores), 4)) if scores else None
    shape: dict = {}
    for r in sections:
        shape.setdefault(r["song_id"], []).append(r)
    ids = {sid for sid, _ in sides} | set(shape)
    out: dict = {}
    for sid in ids:
        nv, bv = sides.get((sid, "vocal"), (0, None))
        nb, bb = sides.get((sid, "inst"), (0, None))
        best = max([b for b in (bv, bb) if b is not None], default=None)
        secs = shape.get(sid, [])
        total = sum(max(0.0, (s["end_sec"] or 0) - (s["start_sec"] or 0)) for s in secs)
        known = [s for s in secs if s["section_class"] not in (None, "unknown")]
        sung = sum(max(0.0, s["end_sec"] - s["start_sec"]) for s in known
                   if s["section_class"] in ("vocal", "mixed"))
        out[sid] = {
            "as_vocal": nv, "as_bed": nb,
            "best_pct": pct(best) if (pct and best is not None) else None,
            # Each role's own best, so the dock can open on the side that
            # holds best_pct (App.jsx strongerRole) and the switch can show both.
            "best_pct_vocal": pct(bv) if (pct and bv is not None) else None,
            "best_pct_bed": pct(bb) if (pct and bb is not None) else None,
            # NULL, not 0, until the vocal stem has been measured.
            "vocal_coverage": round(sung / total, 3) if known and total > 0 else None,
            "vocal_sections": sum(1 for s in known if s["section_class"] == "vocal"),
        }
    shapes = {sid: [[round(s["start_sec"], 2), round(s["end_sec"], 2), s["label"],
                     None if s["energy"] is None else round(s["energy"], 3),
                     None if s["vocal_presence"] is None else round(s["vocal_presence"], 3)]
                    for s in secs] for sid, secs in shape.items()}
    return out, shapes


# The half/double-time suspicion is part of a pair's recipe too, so it lives
# with it (matcher/recipe.py); re-exported here for the Library's rows.
from matcher.recipe import TEMPO_HIGH, TEMPO_LOW, tempo_hint  # noqa: E402,F401


def _dominant_class(classes: dict) -> Optional[str]:
    """Which of vocal / instrumental / mixed this track mostly is.

    'unknown' never wins: a track whose stems were never measured has no class,
    and saying 'unknown' would put it in a filter bucket alongside tracks that
    were measured and came out ambiguous. None means "we have not measured this",
    and the UI shows it as such.
    """
    known = {k: v for k, v in (classes or {}).items() if k != "unknown"}
    if not known:
        return None
    return max(known.items(), key=lambda kv: (kv[1], kv[0]))[0]


# ── The Library payload, kept while the database is unchanged ────────────────
# Building it reads every song, feature row, section and the whole candidates
# table: ~3.7 s at 10,000 tracks. It depends on nothing but stored rows, so
# the encoded body (and its gzip) is kept and served again until a commit from
# ANY connection changes the file — SQLite's `PRAGMA data_version` on one
# long-lived connection of our own says exactly that, for every writer, with
# no timestamp a writer could forget to stamp. The server warms it at start
# (warm_library_cache), so the first page load after a start is served from it.
_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict = {}
_DV_CONNS: dict = {}


def _data_version(db_path) -> Optional[int]:
    import sqlite3
    key = str(db_path)
    try:
        conn = _DV_CONNS.get(key)
        if conn is None:
            conn = _DV_CONNS[key] = sqlite3.connect(key, check_same_thread=False)
        return int(conn.execute("PRAGMA data_version").fetchone()[0])
    except Exception:  # noqa: BLE001 — no version: never serve from the cache
        _DV_CONNS.pop(key, None)
        return None


def library_payload() -> tuple[bytes, bytes]:
    """(json, gzip) of GET /api/tracks, rebuilt only when the database moved."""
    import gzip
    import json
    from database import models
    db = models.DB_PATH
    with _LIB_LOCK:
        dv = _data_version(db)
        hit = _LIB_CACHE.get(str(db))
        if dv is not None and hit and hit["dv"] == dv:
            return hit["body"], hit["gz"]
        body = json.dumps(build_tracks_payload(), separators=(",", ":"),
                          default=str).encode("utf-8")
        gz = gzip.compress(body, compresslevel=5)
        if dv is not None:
            _LIB_CACHE[str(db)] = {"dv": dv, "body": body, "gz": gz}
        return body, gz


def warm_library_cache() -> None:
    """Build the Library payload once, off the request path (server start)."""
    try:
        library_payload()
    except Exception:  # noqa: BLE001 — a cold cache only costs the first load
        log.exception("could not warm the library payload")


@router.get("")
def list_tracks(request: Request):
    body, gz = library_payload()
    if "gzip" in (request.headers.get("accept-encoding") or ""):
        return Response(gz, media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(body, media_type="application/json")


def build_tracks_payload() -> dict:
    from analysis import attributes
    songs = get_all_songs()
    stems = _stems_by_song()
    raw_full, raw_vocals, raw_inst = (_raw_features_by_song(st)
                                      for st in ("full", "vocals", "instrumental"))
    features_full   = _features_by_song("full", raw_full)
    features_vocals = _features_by_song("vocals", raw_vocals)
    features_inst   = _features_by_song("instrumental", raw_inst)
    section_counts  = _section_counts_by_song()
    mash, shapes    = _mash_summary_by_song()

    # How many uploads of the same work each track has (A.2). Sent as a count
    # rather than the raw cluster id so the UI can say "3 versions" without a
    # second request.
    variant_sizes: dict = {}
    for s in songs:
        cid = s.get("variant_cluster")
        if cid:
            variant_sizes[cid] = variant_sizes.get(cid, 0) + 1

    rows = []
    for s in songs:
        sid = s["id"]
        stem_paths = stems.get(sid, {})
        # 'full' exists if either the stems table has it OR raw_path is set
        has_full = "full" in stem_paths or bool(s.get("raw_path"))
        feats = {}
        if sid in features_full:
            feats["full"] = features_full[sid]
        if sid in features_vocals:
            feats["vocals"] = features_vocals[sid]
        if sid in features_inst:
            feats["instrumental"] = features_inst[sid]
        rows.append({
            **s,
            "stems": {
                "full": has_full,
                "vocals": "vocals" in stem_paths,
                "instrumental": "instrumental" in stem_paths,
                "drums": "drums" in stem_paths,
                "bass": "bass" in stem_paths,
                "other": "other" in stem_paths,
                # e.g. "demucs:htdemucs:4:unified"
                "separator": stem_paths.get("__separator__"),
            },
            "features": feats or None,
            "section_count": section_counts.get(sid, {}).get("count", 0),
            "section_classes": section_counts.get(sid, {}).get("classes", {}),
            "track_class": _dominant_class(section_counts.get(sid, {}).get("classes")),
            "variant_count": variant_sizes.get(s.get("variant_cluster"), 0),
            "mash": mash.get(sid),
            "tempo_hint": tempo_hint(raw_full.get(sid)),
            "shape": shapes.get(sid),
            "audio_provenance": _provenance(s.get("audio_provenance")),
            # Every captured attribute, from the one catalogue the Analysis
            # panel reads (analysis/attributes.py): the Library shows the ones
            # toggled on as columns without a request per track.
            "attrs": attributes.extract(raw_full.get(sid), raw_vocals.get(sid),
                                        raw_inst.get(sid)),
        })
    return {"count": len(rows), "tracks": rows}


def _provenance(raw: Optional[str]) -> Optional[dict]:
    """songs.audio_provenance decoded for the browser; None when unrecorded."""
    import json
    try:
        value = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@router.post("/{song_id}/process")
def queue_process(song_id: int) -> dict:
    """Run (or resume) the full download → stems → analyse → structure pipeline
    for one track through the bounded queue. Also the Retry action for a track
    stuck at an error_* status — the pipeline picks up from the failed stage."""
    conn = get_conn()
    row = conn.execute("SELECT id FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")

    job_id = queue_runner.enqueue_song(song_id, priority=PRIORITY_USER)
    return {"job_id": job_id}


def prefetch_partners(song_id: int, k: int) -> list[int]:
    """The ``k`` unfinished tracks likeliest to pair with this one, best first.

    Unfinished = still waiting on stems or the full analysis (an error waits for
    Retry and is not offered). Ranked on what the quick tier already measured on
    each mix — tempo (half/double aware) times Camelot compatibility, the same
    functions the matcher's gate starts from — so the partners you will be shown
    once everything is processed are the ones processed first. A track the quick
    tier has not reached ranks last, by arrival."""
    from matcher.match import bpm_score, camelot_score
    conn = get_conn()
    try:
        me = conn.execute(
            "SELECT bpm, camelot FROM features WHERE song_id=? AND stem_type='full'",
            (song_id,)).fetchone()
        rows = conn.execute(
            """SELECT s.id, f.bpm, f.camelot FROM songs s
               LEFT JOIN features f ON f.song_id = s.id AND f.stem_type = 'full'
               WHERE s.id != ? AND s.status IN ('queued', 'downloaded', 'stemmed')
               ORDER BY s.id""", (song_id,)).fetchall()
    finally:
        conn.close()
    if k <= 0 or not rows:
        return []

    def _fit(r) -> float:
        if not me or not me["bpm"] or not r["bpm"]:
            return -1.0
        return bpm_score(me["bpm"], r["bpm"]) * camelot_score(me["camelot"], r["camelot"])

    ranked = sorted(rows, key=lambda r: -_fit(r))      # stable: arrival breaks ties
    return [int(r["id"]) for r in ranked[:k]]


@router.post("/{song_id}/prefetch")
def prefetch(song_id: int) -> dict:
    """Selecting a track (a Library row, the track detail screen): move it and
    its likeliest partners ahead of the import queue at PRIORITY_PREFETCH, so
    the pairs you are about to look at are the ones separated next. Cheap and
    idempotent — the UI calls it on every selection; a job already at least as
    urgent is left alone, and nothing is ever lowered."""
    from config import PREFETCH_PARTNERS, PRIORITY_PREFETCH
    conn = get_conn()
    row = conn.execute("SELECT id FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    out = [queue_runner.prioritise(song_id, PRIORITY_PREFETCH)]
    for pid in prefetch_partners(song_id, PREFETCH_PARTNERS):
        out.append(queue_runner.prioritise(pid, PRIORITY_PREFETCH))
    return {"tracks": out}


@router.post("/{song_id}/reverify")
def queue_reverify(song_id: int, background: BackgroundTasks) -> dict:
    """Re-check this track's cached audio for a stale ~30s Go+ preview and, if
    found, re-download the full version and reprocess it."""
    conn = get_conn()
    row = conn.execute("SELECT id, raw_path FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    if not row["raw_path"]:
        raise HTTPException(status_code=400, detail="track is not downloaded yet")

    job_id = jobs.new_job(kind="reverify", song_id=song_id, message="Queued for re-verify")
    background.add_task(reverify_worker.run, job_id, song_id)
    return {"job_id": job_id}


@router.post("/{song_id}/download")
def queue_download(song_id: int, background: BackgroundTasks) -> dict:
    conn = get_conn()
    row = conn.execute("SELECT id FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")

    job_id = jobs.new_job(kind="download", song_id=song_id, message="Queued for download")
    background.add_task(download_worker.run, job_id, song_id)
    return {"job_id": job_id}


@router.post("/{song_id}/separate")
def queue_separate(song_id: int, background: BackgroundTasks) -> dict:
    conn = get_conn()
    row = conn.execute(
        "SELECT id, raw_path FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    if not row["raw_path"]:
        raise HTTPException(status_code=400, detail="track is not downloaded yet")

    job_id = jobs.new_job(kind="separate", song_id=song_id,
                          message="Queued for stem separation")
    background.add_task(stems_worker.run, job_id, song_id)
    return {"job_id": job_id}


@router.post("/{song_id}/analyze")
def queue_analyze(song_id: int, background: BackgroundTasks) -> dict:
    conn = get_conn()
    row = conn.execute(
        "SELECT id, raw_path FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    if not row["raw_path"]:
        raise HTTPException(status_code=400, detail="track is not downloaded yet")

    job_id = jobs.new_job(kind="analyze", song_id=song_id, message="Queued for analysis")
    background.add_task(analysis_worker.run, job_id, song_id)
    return {"job_id": job_id}


@router.post("/{song_id}/structure")
def queue_structure(song_id: int, background: BackgroundTasks) -> dict:
    """Detect song structure (intro/verse/chorus/drop/…) as its own step,
    independent of feature analysis — only needs the full mix downloaded."""
    conn = get_conn()
    row = conn.execute(
        "SELECT id, raw_path FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    if not row["raw_path"]:
        raise HTTPException(status_code=400, detail="track is not downloaded yet")

    job_id = jobs.new_job(kind="structure", song_id=song_id,
                          message="Queued for structure detection")
    background.add_task(structure_worker.run, job_id, song_id)
    return {"job_id": job_id}


class FeatureCorrection(BaseModel):
    bpm: Optional[float] = None
    key: Optional[str] = None
    mode: Optional[str] = None


@router.patch("/{song_id}/features")
def correct_features(song_id: int, body: FeatureCorrection) -> dict:
    """Manually correct a track's detected BPM and/or key.

    Auto-detected tempo (octave errors) and key (major/minor confusion) are
    often wrong and silently poison every match for the track. The correction
    is written to all of the song's stem rows and Camelot is recomputed.
    Mashup candidates are NOT auto-rescored — re-run 'Score library' afterwards.
    """
    if body.bpm is None and body.key is None and body.mode is None:
        raise HTTPException(status_code=400, detail="nothing to update")
    if body.bpm is not None and body.bpm <= 0:
        raise HTTPException(status_code=400, detail="bpm must be > 0")
    if body.key is not None and body.key not in _KEY_NAMES:
        raise HTTPException(status_code=400,
                            detail=f"key must be one of {sorted(_KEY_NAMES)}")
    if body.mode is not None and body.mode not in _MODES:
        raise HTTPException(status_code=400, detail="mode must be 'major' or 'minor'")

    updated = update_features_manual(song_id, bpm=body.bpm, key=body.key,
                                     mode=body.mode)
    if updated == 0:
        raise HTTPException(
            status_code=404,
            detail="track has no analysed features yet — analyze it first",
        )
    return {"updated_rows": updated, "features": get_features_for_song(song_id, "full")}


# Each hook role is cut from the stem it will be heard in.
_HOOK_ROLE_STEMS = {"vocal": "vocals", "bed": "instrumental"}


@router.get("/{song_id}/hook")
def get_hook(song_id: int, role: str = "vocal") -> dict:
    """The 16 bars of this track worth previewing, for 'vocal' or 'bed'.

    Computes and stores the window on first request when it is absent, so
    tracks analysed before hooks existed backfill on demand rather than needing
    a full re-run of the pipeline.
    """
    if role not in _HOOK_ROLE_STEMS:
        raise HTTPException(
            status_code=400,
            detail=f"role must be one of {sorted(_HOOK_ROLE_STEMS)}")
    stem = _HOOK_ROLE_STEMS[role]

    feat = get_features_for_song(song_id, stem) or get_features_for_song(song_id, "full")
    if not feat:
        raise HTTPException(
            status_code=404,
            detail="track has no analysed features yet — analyze it first")

    if feat.get("hook_start") is not None and feat.get("hook_end") is not None:
        return {"song_id": song_id, "role": role, "stem": stem,
                "hook_start": feat["hook_start"], "hook_end": feat["hook_end"],
                "cached": True}

    from analysis.hooks import pick_hook
    hook = pick_hook(get_sections(song_id), feat, role=role)
    if not hook:
        raise HTTPException(
            status_code=404,
            detail="not enough structure or energy data to choose a hook")
    update_hook(song_id, stem, hook)
    return {"song_id": song_id, "role": role, "stem": stem,
            "hook_start": hook["hook_start"], "hook_end": hook["hook_end"],
            "cached": False}


@router.get("/{song_id}/hook/audio")
def stream_hook(song_id: int, stem: str = "vocals",
                start: Optional[float] = None, end: Optional[float] = None):
    """Serve the pre-rendered 16-bar hook clip, rendering it on a cache miss.

    This is the request the ranked list makes on every keypress, so a warm hit
    is a plain file serve. A cold one is a seek-and-copy of a byte range that
    already exists on disk — no DSP, no decode.

    `start`/`end` (seconds) serve that exact span instead — the ranked list
    sends the candidate's winning section pair (T3.3) so the preview is the
    moment the pair was chosen for, not each track's generic hook. Windowed
    clips cache under their own name, so stepping back to a row is still a
    file serve.
    """
    from api.workers.hook_worker import HookRenderError, render_hook
    if (start is None) != (end is None):
        raise HTTPException(status_code=400,
                            detail="pass both start and end, or neither")
    try:
        path = Path(render_hook(song_id, stem, start=start, end=end))
    except HookRenderError as exc:
        # Missing dependency is a capability gap (501); everything else is a
        # missing artefact (404). Neither is ever a bare 500.
        status = 501 if "soundfile is not installed" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    return FileResponse(
        path,
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"},
        filename=path.name,
    )


class BeatPhaseUpdate(BaseModel):
    stem: str = "full"
    phase: int = 0


@router.patch("/{song_id}/beat-phase")
def set_beat_phase(song_id: int, body: BeatPhaseUpdate) -> dict:
    """Declare which beat of the bar the grid starts on (alt+click in Studio).

    Phase detection is a guess from onset strength and a syncopated or
    quiet-intro track will fool it. The user's ear is not a guess, so a manual
    value overrides detection — and it is written only to the stem being
    viewed, since each stem has its own beat grid.
    """
    if body.stem not in _STEM_TYPES:
        raise HTTPException(status_code=400,
                            detail=f"stem must be one of {sorted(_STEM_TYPES)}")
    if body.phase not in (0, 1, 2, 3):
        raise HTTPException(status_code=400,
                            detail="phase must be 0, 1, 2 or 3 (position within a 4/4 bar)")

    conn = get_conn()
    cur = conn.execute(
        "UPDATE features SET beat_phase=? WHERE song_id=? AND stem_type=?",
        (body.phase, song_id, body.stem),
    )
    if cur.rowcount:
        mark_pairs_input(conn, song_id)
    conn.commit()
    updated = cur.rowcount
    conn.close()
    if updated == 0:
        raise HTTPException(
            status_code=404,
            detail=f"no analysed '{body.stem}' features for this track — analyze it first",
        )
    return {"song_id": song_id, "stem": body.stem, "beat_phase": body.phase}


def _unlink_files(paths: list[str]) -> int:
    """Best-effort delete of on-disk audio/stem files. Returns how many were
    actually removed; missing/locked files are skipped silently."""
    removed = 0
    for p in paths:
        try:
            fp = Path(p)
            if fp.exists():
                fp.unlink()
                removed += 1
        except OSError:
            pass
    return removed


@router.delete("/{song_id}")
def delete_track(song_id: int) -> dict:
    """Remove a song from the library entirely: delete its DB rows (features,
    sections, stems, mashup candidates, and the songs row) and its audio/stem
    files on disk. Mainly used to clean up tracks downloaded under a wrong URL."""
    result = delete_song(song_id)
    if not result["existed"]:
        raise HTTPException(status_code=404, detail="song not found")
    removed = _unlink_files(result["files"])
    return {"deleted": True, "song_id": song_id, "files_removed": removed}


class UrlUpdate(BaseModel):
    source_url: str
    # Set when the link was chosen from the "Wrong audio?" picker: the upload's
    # title, uploader and duration_secs, recorded as the audio's provenance.
    pick: Optional[dict] = None


@router.get("/{song_id}/audio-candidates")
def audio_candidates(song_id: int) -> dict:
    """YouTube uploads that could be this track's audio, for the "Wrong audio?"
    picker. Every hit carries the same verdict the download fallback applies
    (passes / reason / duration_delta against the linked record), so the picker
    and the pipeline cannot disagree about what counts as the record. Rejected
    hits are still listed: the picker explains, it does not forbid."""
    conn = get_conn()
    row = conn.execute(
        "SELECT id, title, artist, source_url, origin_url, origin_duration_secs "
        "FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")

    from downloader.download import expected_length, youtube_candidates

    expected = expected_length(row["origin_duration_secs"])
    hits = youtube_candidates(row["title"] or "", row["artist"] or "", expected,
                              exhaustive=True)
    current = row["source_url"] or ""
    for hit in hits:
        hit["in_use"] = normalize_url(hit["url"]) == current
    return {
        "song_id": song_id,
        "title": row["title"],
        "artist": row["artist"],
        "origin_url": row["origin_url"],
        "expected_duration": expected,
        "current_url": current,
        "candidates": hits,
    }


@router.post("/{song_id}/audio-confirm")
def confirm_track_audio(song_id: int) -> dict:
    """You listened, and this track's audio is the record.

    For a YouTube substitute — verified (YT) or from before verification (YT?)
    — this settles it: the suspect-audio scan stops counting the track and the
    library chip reads as confirmed. Pinned to the current link, so a download
    from a different one starts unconfirmed again."""
    from database.models import confirm_audio

    conn = get_conn()
    exists = conn.execute("SELECT 1 FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not exists:
        raise HTTPException(status_code=404, detail="song not found")
    prov = confirm_audio(song_id)
    if prov is None:
        raise HTTPException(status_code=409,
                            detail="This track has no downloaded audio to confirm yet.")
    return {"song_id": song_id, "audio_provenance": prov}


@router.patch("/{song_id}/url")
def change_url(song_id: int, body: UrlUpdate) -> dict:
    """Repoint a song at a corrected source URL. Because the current audio/stems/
    analysis belong to the OLD url, this resets the pipeline: it deletes the
    stale audio + derived rows, sets status back to 'queued', and re-runs the
    full download → stems → analyze → structure chain from the new URL.

    The import link (origin_url) is left alone, and the audio's provenance says
    this was your choice — so the suspect-audio scan never second-guesses it."""
    new_url = normalize_url(body.source_url or "")
    if not new_url:
        raise HTTPException(status_code=400, detail="source_url is required")
    if classify_url(new_url)[0] == "unknown":
        raise HTTPException(
            status_code=400,
            detail="Unrecognised link — paste a SoundCloud or YouTube URL.")
    pick = body.pick or {}
    provenance = {"via": "manual", "url": new_url,
                  **{k: pick[k] for k in ("title", "uploader", "duration_secs")
                     if pick.get(k) is not None}}
    try:
        result = update_song_url(song_id, new_url, provenance=provenance)
    except ValueError as exc:
        msg = str(exc)
        if "already uses" in msg:
            raise HTTPException(status_code=409, detail=msg)
        if "not found" in msg:
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    _unlink_files(result["files"])
    job_id = queue_runner.enqueue_song(song_id, priority=PRIORITY_USER)
    return {"updated": True, "song_id": song_id, "source_url": new_url, "job_id": job_id}


@router.get("/{song_id}/sections")
def list_sections(song_id: int) -> dict:
    """Detected structure sections (chorus/verse/drop with timestamps)."""
    conn = get_conn()
    row = conn.execute("SELECT id FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    sections = get_sections(song_id)
    from database.models import section_lines_for
    for s, line in zip(sections, section_lines_for(song_id, sections)):
        s["line"] = line
    return {"count": len(sections), "sections": sections}


class SectionLine(BaseModel):
    start_sec: float
    end_sec: float
    text: str = ""


@router.post("/{song_id}/section-line")
def save_section_line(song_id: int, body: SectionLine) -> dict:
    """The lyric cue of one vocal section ("Shout it out — 1st chorus"),
    typed by you; an empty text clears it. Anchored to the section's
    midpoint in seconds so it survives a structure re-cut."""
    if body.end_sec <= body.start_sec:
        raise HTTPException(status_code=400, detail="end_sec must be after start_sec")
    from database.models import set_section_line
    set_section_line(song_id, body.start_sec, body.end_sec, body.text[:300])
    return {"ok": True}


def _tempo_agrees(stem_bpm, full_bpm, tol: float = 0.03) -> bool:
    """A stem's tempo is consistent with the full mix's: within `tol`, or no
    full-mix tempo to disagree with."""
    if not full_bpm:
        return True
    if not stem_bpm:
        return False
    return abs(stem_bpm / full_bpm - 1.0) <= tol


@router.get("/{song_id}/waveform")
def get_waveform(song_id: int, stem: str = "vocals") -> dict:
    """Waveform envelope (360 normalized RMS points) and beat timestamps for alignment.

    Beat grid source — stems-first with fallback. A stem's own beats are used
    only when its tempo agrees with the full mix's (within 3%, see
    _tempo_agrees); the vocal stem's additionally need a bpm_confidence above
    VOCAL_BEAT_CONFIDENCE_MIN. Otherwise the full-mix grid is used: separation
    adds octave and onset errors to stem beat tracking, and a vocal stem can be
    tracked confidently at a quarter of the tempo (one onset per sung bar).
    The matcher and Studio both take tempo from the full mix for the same
    reason. The 'full' stem always uses its own beats."""
    if stem not in _STEM_TYPES:
        raise HTTPException(status_code=400, detail=f"stem must be one of {sorted(_STEM_TYPES)}")
    conn = get_conn()
    row = conn.execute("SELECT id FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="song not found")
    return waveform_payload(song_id, stem)


def waveform_payload(song_id: int, stem: str) -> dict:
    """The waveform route's body: GET /waveform and the overlay both serve it."""
    feat_stem = get_features_for_song(song_id, stem_type=stem)
    waveform = feat_stem.get("waveform_rms", []) if feat_stem else []

    # beat_phase indexes into beat_times, so it must come from whichever stem
    # actually supplied the beats — a phase read off a different beat array
    # points at the wrong beat and moves every bar line.
    beat_times, beat_source = [], stem
    beat_feat = feat_stem
    if stem == "full":
        beat_times = (feat_stem or {}).get("beat_times") or []
    else:
        feat_full = get_features_for_song(song_id, stem_type="full")
        stem_beats = (feat_stem or {}).get("beat_times") or []
        trusted = bool(stem_beats) and _tempo_agrees(
            (feat_stem or {}).get("bpm"), (feat_full or {}).get("bpm"))
        if stem == "vocals":
            confidence = (feat_stem or {}).get("bpm_confidence") or 0.0
            trusted = trusted and confidence >= VOCAL_BEAT_CONFIDENCE_MIN
        if trusted or (stem_beats and not feat_full):
            beat_times = stem_beats
        else:
            beat_times = feat_full.get("beat_times", []) if feat_full else []
            beat_source, beat_feat = "full", feat_full

    return {
        "song_id": song_id, "stem": stem, "waveform": waveform,
        "beat_times": beat_times, "beat_source": beat_source,
        "beat_phase": (beat_feat or {}).get("beat_phase") or 0,
    }


# ── The ghost-slot overlay (readme §3 Track detail, §5.7) ─────────────────────
#
# One vocal section over one bed section, every landing priced
# (matcher/overlay.py). Kept per pair key and phrase until anything it reads
# moves (overlay_fingerprint), so stepping partners and back, or re-opening
# the panel, costs a dictionary lookup.

_OVERLAY_CACHE: "dict" = {}
_OVERLAY_MAX = 64
_OVERLAY_LOCK = threading.Lock()


def overlay_fingerprint(bed_id: int, vocal_id: int) -> tuple:
    """Changes whenever anything the overlay reads changes: either song's
    scoring inputs (every writer bumps pairs_input_at, readme §7) and the
    library's (the song terms are z-scored against it), their stems'
    quality, sections, phrases, feature rows and frame sidecars, the
    library's harmony threshold and Drop-in floors, the active learned model —
    and the live scoring settings, which are not in the database."""
    import json as _json
    from config import (current_float, current_scoring_settings,
                        current_section_weights)
    from matcher.patterns import current_patterns
    ids = (int(bed_id), int(vocal_id))
    conn = get_conn()
    try:
        db_part = tuple(conn.execute(
            """SELECT (SELECT MAX(pairs_input_at) FROM songs),
                      (SELECT GROUP_CONCAT(id || ':' || COALESCE(pairs_input_at, '')
                                           || ':' || COALESCE(duration_secs, ''))
                         FROM songs WHERE id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(SUM(quality), 0)
                         FROM stems WHERE song_id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0)
                         FROM features WHERE song_id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0)
                         FROM sections WHERE song_id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0)
                         FROM sections_allin1 WHERE song_id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0)
                         FROM vocal_phrases WHERE song_id IN (?, ?)),
                      (SELECT COUNT(*) || ':' || COALESCE(GROUP_CONCAT(
                              stem_type || COALESCE(content_hash, '')), '')
                         FROM analysis_frames WHERE song_id IN (?, ?)),
                      (SELECT GROUP_CONCAT(key || '=' || COALESCE(value, ''))
                         FROM app_prefs WHERE key IN ('harmony_unsure_below',
                                                      'dropin_floor')),
                      (SELECT COUNT(*) || ':' || COALESCE(GROUP_CONCAT(
                              id || '@' || COALESCE(activated_at, '')), '')
                         FROM models WHERE active = 1)""",
            ids * 7).fetchone())
    finally:
        conn.close()
    settings = _json.dumps([current_scoring_settings(), current_section_weights(),
                            current_patterns(),
                            [current_float(k) for k in ("timing_tol_ms", "timing_weight",
                                                        "slot_weight", "original_weight",
                                                        "dropin_bonus")]],
                           sort_keys=True, default=str)
    return db_part + (settings,)


def overlay_payload(bed_id: int, vocal: int, vs: int, bs: int, phrase: int = 0) -> dict:
    """The overlay as the route serves it, cached by pair key + fingerprint."""
    from database import models as _models
    from matcher import overlay as _overlay
    key = (str(_models.DB_PATH), int(bed_id), int(vocal), int(vs), int(bs), int(phrase))
    fp = overlay_fingerprint(bed_id, vocal)
    with _OVERLAY_LOCK:
        hit = _OVERLAY_CACHE.get(key)
    if hit is not None and hit[0] == fp:
        return hit[1]
    core = _overlay.build(bed_id, vocal, vs, bs, phrase)
    if core is None:
        raise HTTPException(status_code=409,
                            detail="both songs need separated, analysed stems")
    if core.get("error"):
        raise HTTPException(status_code=404, detail=core["error"])
    from api.routes.mashups import _with_playback_terms
    rows = core["placements"]
    ranks = _models.candidate_ranks(_models.DB_PATH)
    for r in rows:
        r["score_percentile"] = ranks.rank("vocal_over_instrumental", "score_total",
                                           r.get("score_total"))
    _with_playback_terms(rows)
    conn = get_conn()
    try:
        meta = {r["id"]: dict(r) for r in conn.execute(
            "SELECT id, title, artist, duration_secs FROM songs WHERE id IN (?, ?)",
            (int(bed_id), int(vocal))).fetchall()}
    finally:
        conn.close()
    core["bed"] = {**meta.get(int(bed_id), {}),
                   "bpm": rows[0]["inst_bpm"] if rows else None,
                   "camelot": rows[0]["inst_camelot"] if rows else None}
    core["vocal"] = {**meta.get(int(vocal), {}),
                     "bpm": rows[0]["vocal_bpm"] if rows else None,
                     "camelot": rows[0]["vocal_camelot"] if rows else None}
    dur = core["bed"].get("duration_secs")
    if dur:
        core["view"][1] = round(min(core["view"][1], float(dur)), 3)
    # The waveform route's own envelopes: the bed's instrumental, the vocal it
    # used to carry (the ghost) and the incoming vocal, each over its whole
    # track (the canvas maps the incoming one onto the bed's timeline).
    core["waves"] = {
        "bed": waveform_payload(int(bed_id), "instrumental")["waveform"],
        "ghost": waveform_payload(int(bed_id), "vocals")["waveform"],
        "vocal": waveform_payload(int(vocal), "vocals")["waveform"],
    }
    with _OVERLAY_LOCK:
        if len(_OVERLAY_CACHE) >= _OVERLAY_MAX:
            _OVERLAY_CACHE.pop(next(iter(_OVERLAY_CACHE)))
        _OVERLAY_CACHE[key] = (fp, core)
    return core


@router.get("/{bed_id}/overlay")
def get_overlay(bed_id: int, vocal: int, vs: int, bs: int, request: Request,
                phrase: int = 0, offset_bars: int = 0):
    """The ghost-slot overlay: ``vocal``'s section ``vs`` over this track's
    section ``bs``, on this track's timeline, every landing priced
    (matcher/overlay.build). ``current`` names the placement asked for by
    ``offset_bars`` (bars from the library run's landing), falling back to the
    library's own when that landing does not exist."""
    core = overlay_payload(bed_id, vocal, vs, bs, phrase)
    offsets = [p["offset_bars"] for p in core["placements"]]
    current = int(offset_bars) if int(offset_bars) in offsets else (0 if 0 in offsets else
                                                                     (offsets[0] if offsets else None))
    # The JSON FastAPI would have sent, gzipped when the browser asks: the
    # payload is ~83 KB, ~11 KB gzipped (readme §8), and a drag re-asks it.
    import gzip
    from fastapi.encoders import jsonable_encoder
    from fastapi.responses import JSONResponse
    body = JSONResponse(jsonable_encoder({**core, "current": current})).body
    if "gzip" in (request.headers.get("accept-encoding") or ""):
        return Response(gzip.compress(body, compresslevel=5), media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(body, media_type="application/json")


@router.get("/{song_id}/audio/{stem_type}")
def stream_audio(song_id: int, stem_type: str):
    if stem_type not in _STEM_TYPES:
        raise HTTPException(status_code=400, detail=f"stem_type must be one of {sorted(_STEM_TYPES)}")

    path = resolve_audio_path(song_id, stem_type)
    if path is None:
        raise HTTPException(status_code=404, detail=f"no {stem_type} audio for song {song_id}")

    return FileResponse(
        path,
        media_type=_AUDIO_MEDIA.get(stem_type, "application/octet-stream"),
        headers={"Accept-Ranges": "bytes"},
        filename=path.name,
    )


# ── Bulk reprocessing ─────────────────────────────────────────────────────────
# Phases D and E added features that only exist on tracks analysed since. An
# existing library keeps working, but none of it appears until those tracks are
# re-processed — and doing that one ⟳ at a time across ~900 tracks is not a
# thing anyone will do.

class BulkRequest(BaseModel):
    action: str = "analyze"        # analyze | separate | process
    scope: str = "stale"           # stale | all | ids
    song_ids: Optional[list[int]] = None


@router.get("/staleness")
def track_staleness() -> dict:
    """Which generation of features the library is missing, per feature group.

    Reported per group rather than as one number so the UI can say WHAT is
    missing, and so a user who does not want four-stem is not told their library
    needs hours of work."""
    from api.workers.bulk_worker import staleness
    return staleness()


@router.post("/bulk")
def queue_bulk(req: BulkRequest, background: BackgroundTasks) -> dict:
    from api.workers import bulk_worker

    if req.action not in bulk_worker.ACTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"action must be one of {sorted(bulk_worker.ACTIONS)}")
    if req.scope not in ("stale", "all", "ids"):
        raise HTTPException(status_code=400,
                            detail="scope must be stale|all|ids")

    if req.scope == "ids":
        song_ids = sorted(set(req.song_ids or []))
        if not song_ids:
            raise HTTPException(status_code=400,
                                detail="scope 'ids' needs a non-empty song_ids list")
        conn = get_conn()
        known = {r["id"] for r in conn.execute("SELECT id FROM songs").fetchall()}
        conn.close()
        missing = sorted(set(song_ids) - known)
        if missing:
            raise HTTPException(status_code=404,
                                detail=f"unknown song id(s): {missing}")
    elif req.scope == "stale":
        song_ids = bulk_worker.stale_song_ids(req.action)
    else:
        song_ids = bulk_worker.all_song_ids(req.action)

    if not song_ids:
        raise HTTPException(
            status_code=404,
            detail="Nothing to do — no tracks match that scope."
                   if req.scope != "stale"
                   else "Nothing stale — every track already has current features.")

    job_id = jobs.new_job(kind="bulk",
                          message=f"Queued {len(song_ids)} tracks for {req.action}")
    background.add_task(bulk_worker.run, job_id, req.action, song_ids)
    return {"job_id": job_id, "count": len(song_ids), "action": req.action}
