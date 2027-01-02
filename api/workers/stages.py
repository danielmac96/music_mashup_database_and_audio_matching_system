"""Core pipeline stage functions shared by the single-stage HTTP workers
(api/workers/*_worker.py, triggered by the per-track Library buttons) and the
auto-chaining pipeline_worker (triggered when a playlist is imported).

Each `do_*` function:
  * does its DB + audio work,
  * sets the appropriate ``songs.status`` on success (the lifecycle contract:
    ``queued → downloaded → stemmed → analysed``),
  * on failure sets the terminal ``error_*`` status and raises ``StageError``.

Structure detection is intentionally NOT status-bearing (a track is fully
``analysed`` with or without sections) — ``do_structure`` only writes rows and
raises ``StageError`` on failure so callers can decide whether that is fatal
(the single-stage worker: yes; the pipeline: no, matching still works).

``on_progress`` matches the ``(pct|None, message)`` signature used everywhere.
"""
from __future__ import annotations

import contextlib
import logging
import sqlite3
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Iterator, Optional

from config import (ALLIN1_WORKERS, ANALYSIS_WORKERS, DOWNLOAD_WORKERS,
                    QUICK_WORKERS, STEM_WORKERS)
from database.models import (
    get_conn, replace_sections, update_song_duration, update_song_error,
    update_song_status, upsert_features, upsert_stem,
)

log = logging.getLogger(__name__)

ProgressCb = Optional[Callable[[Optional[int], str], None]]

_ANALYSIS_STEM_ORDER = ("full", "vocals", "instrumental", "bass")

# Stems whose per-frame matrices are kept (analysis/timeseries.py).
_FRAME_STEMS = ("full", "vocals", "instrumental", "bass")

# Analysed for their frames alone: a bass chroma from the bass stem is both
# better and ~13x cheaper than band-passing the mix and taking a CQT of it
# (measured: structure.stem_chroma was 57 s a track). Nothing reads a `features`
# row for the bass, so none is written.
_TONAL_ONLY_STEMS = ("bass",)

# Global concurrency gates, sized to the pipeline worker pools. The pipeline
# queues already bound their own threads, but the Library per-stage buttons run
# on uncapped FastAPI BackgroundTasks — acquiring here bounds EVERY caller
# (queues + buttons) uniformly, so clicking Separate on five tracks still
# runs one Demucs at a time.
_STAGE_GATES = {
    "download": threading.Semaphore(DOWNLOAD_WORKERS),
    "stems": threading.Semaphore(STEM_WORKERS),
    "analysis": threading.Semaphore(ANALYSIS_WORKERS),
    "quick": threading.Semaphore(QUICK_WORKERS),
    "allin1": threading.Semaphore(ALLIN1_WORKERS),
}
# Structure is the same librosa-bound work as the analysis, so it counts
# against the analysis gate rather than adding concurrency of its own — the
# same object, deliberately. One entry per pipeline_worker.STAGES name.
_STAGE_GATES["structure"] = _STAGE_GATES["analysis"]


class StageError(RuntimeError):
    """A pipeline stage failed. ``traceback_text`` carries the formatted
    traceback when the failure came from an exception (for job diagnostics)."""

    def __init__(self, message: str, traceback_text: Optional[str] = None):
        super().__init__(message)
        self.traceback_text = traceback_text


def _tb(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


# ── Timing ────────────────────────────────────────────────────────────────────
# Every stage records how long its own work took (inside the concurrency gate,
# so time spent waiting for a free Demucs slot is not billed to Demucs) into
# analysis_runs. Diagnostics only: record_analysis_run never raises.

# Label for timings of steps that run on the librosa helpers (quality,
# structure); the analysis itself is always Essentia's.
ANALYZER = "librosa"


def _record(grp: str, ms: float, song_id: int, **kw) -> None:
    # Imported per call: tests reload database.models, and a module-scope
    # binding would write to whichever database was configured first.
    from database.models import record_analysis_run
    record_analysis_run(grp, ms, song_id=song_id, **kw)


@contextlib.contextmanager
def _timed(grp: str, song_id: int, **kw) -> Iterator[dict]:
    """Time the block and record it under ``grp``. The yielded dict may be
    given ``audio_secs`` / ``stem_type`` once the block knows them, ``failed``
    for a block that returned without an exception but did not succeed, and
    ``grp`` to re-file the run (reused stems are not a Demucs timing). An
    exception is recorded as a failed run and re-raised."""
    info: dict = {}
    t0 = time.perf_counter()
    try:
        yield info
    except BaseException as exc:
        info.pop("failed", None)
        grp = info.pop("grp", grp)
        _record(grp, (time.perf_counter() - t0) * 1000.0, song_id, ok=False,
                error=f"{type(exc).__name__}: {exc}", **{**kw, **info})
        raise
    failed = bool(info.pop("failed", False))
    grp = info.pop("grp", grp)
    _record(grp, (time.perf_counter() - t0) * 1000.0, song_id, ok=not failed,
            **{**kw, **info})


def _record_steps(prefix: str, song_id: int, timings: dict,
                  stem_type: Optional[str] = None,
                  analyzer: str = ANALYZER) -> None:
    """Persist a per-step ``timings`` dict as produced by analyze_file or
    detect_sections: one row per step, named ``<prefix>.<step>``. A step served
    from the feature cache is filed as ``<prefix>.<step>.cached`` (0 ms), so the
    real timings keep their medians and the hit count is still visible."""
    audio_secs = timings.get("audio_secs")
    failed = set(timings.get("failed_steps") or ())
    for step, ms in timings.items():
        if step in ("audio_secs", "failed_steps", "cached_steps") \
                or not isinstance(ms, (int, float)):
            continue
        _record(f"{prefix}.{step}", ms, song_id, stem_type=stem_type,
                audio_secs=audio_secs, ok=step not in failed, analyzer=analyzer)
    for step in timings.get("cached_steps") or ():
        _record(f"{prefix}.{step}.cached", 0.0, song_id, stem_type=stem_type,
                analyzer=analyzer)


def _hash_inputs(paths: dict[str, Optional[Path]]) -> dict[str, Optional[str]]:
    """Content hash per role for the files that exist. A file that exists but
    cannot be hashed maps to the marker '!', which no key accepts, so a group
    reading it is simply not cached (rather than cached as if it were absent)."""
    from analysis.cache import content_hash
    out: dict[str, Optional[str]] = {}
    for role, p in paths.items():
        if p is None:
            out[role] = None
        else:
            out[role] = content_hash(p) or "!"
    return out


def _combo_key(hashes: dict[str, Optional[str]], required: tuple) -> Optional[str]:
    from analysis.cache import combo_hash
    if "!" in hashes.values():
        return None
    return combo_hash(hashes, required=required)


def _stem_paths(song_id: int) -> dict[str, str]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT stem_type, file_path FROM stems WHERE song_id=?", (song_id,)
    ).fetchall()
    conn.close()
    return {r["stem_type"]: r["file_path"] for r in rows}


# ── Download ──────────────────────────────────────────────────────────────────

def _record_actual_source(song_id: int, old_url: str, new_url: str) -> None:
    """Point the song row at the URL the audio actually came from.

    SoundCloud can refuse a track (DRM/Go+/geo, or serve a 30s preview) and the
    downloader then finds it on YouTube instead. Without this the row keeps
    claiming SoundCloud provenance for YouTube audio, so a re-download or
    re-verify goes back to the URL that never worked.

    songs.source_url is UNIQUE: if another song already owns the fallback URL,
    keep the original rather than fail the download — the audio is on disk and
    the stage succeeded either way."""
    from ingest.sources import classify_url, normalize_url

    url = normalize_url(new_url) or new_url
    source = classify_url(url)[0]
    conn = get_conn()
    try:
        conn.execute("UPDATE songs SET source_url=?, source=? WHERE id=?",
                     (url, source, song_id))
        conn.commit()
        log.info("song %s: audio came from %s, not %s — source_url updated",
                 song_id, url, old_url)
    except sqlite3.IntegrityError:
        conn.rollback()
        log.warning("song %s: fallback URL %s already belongs to another song — "
                    "leaving source_url as %s", song_id, url, old_url)
    finally:
        conn.close()


def _record_provenance(song_id: int, row, result) -> None:
    """Write songs.audio_provenance: where this file's audio came from.

    A fallback reports what it substituted and why it was trusted. A direct
    download is the row's own link — except that a manual pick of that same link
    keeps saying so, so "you chose this upload" survives a re-download."""
    import json

    from database.models import set_audio_provenance
    from ingest.sources import classify_url, normalize_url

    if result.provenance:
        prov = dict(result.provenance)
        prov["url"] = normalize_url(prov.get("url") or "") or prov.get("url")
        set_audio_provenance(song_id, prov)
        return
    try:
        current = json.loads(row["audio_provenance"] or "null") or {}
    except (TypeError, ValueError):
        current = {}
    # A manual pick or a confirmation of this same link is your decision, and
    # downloading the same link again does not change the audio it vouches for.
    if ((current.get("via") == "manual" or current.get("confirmed"))
            and current.get("url") == row["source_url"]):
        return
    set_audio_provenance(song_id, {"via": classify_url(row["source_url"])[0],
                                   "url": row["source_url"]})


def do_download(song_id: int, on_progress: ProgressCb = None) -> dict:
    from downloader.download import DownloadError, download_track, expected_length

    conn = get_conn()
    row = conn.execute(
        "SELECT id, title, artist, source_url, origin_duration_secs, audio_provenance, "
        "raw_path, duration_secs FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")
    from analysis.cache import content_hash
    from database.models import own_files
    old = Path(row["raw_path"]) if row["raw_path"] else None
    old_hash = content_hash(old) if old and old.exists() else None
    old_secs = _mix_secs(old) if old_hash else row["duration_secs"]

    try:
        with _STAGE_GATES["download"], _timed("download", song_id):
            result = download_track(
                song_id=row["id"], title=row["title"], source_url=row["source_url"],
                artist=row["artist"] or "", on_progress=on_progress,
                # The length of the record the row was LINKED to — never
                # duration_secs, which a previous substitute may have rewritten.
                expected_duration=expected_length(row["origin_duration_secs"]),
                out_path=own_files(song_id).get("full"),
            )
    except DownloadError as exc:
        # Classified failure (DRM / Go+ / geo / private / removed / network /
        # outdated yt-dlp) — the message is already user-facing.
        msg = str(exc)
        log.warning("download failed for song %s: %s", song_id, msg)
        update_song_error(song_id, "error_download", msg)
        raise StageError(msg, _tb(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("download_track raised")
        msg = f"Download error: {type(exc).__name__}: {exc}"
        update_song_error(song_id, "error_download", msg)
        raise StageError(msg, _tb(exc))

    if result and result.path.exists():
        if old and (old_hash is None or content_hash(result.path) != old_hash):
            from ingest.match_score import duration_agrees
            _forget_old_audio(song_id, duration_agrees(
                result.duration_secs or _mix_secs(result.path), old_secs))
        update_song_status(song_id, "downloaded", raw_path=str(result.path))
        # New audio (or the same audio re-fetched): the quick tier runs for it
        # again — a cache hit when the bytes did not change.
        from database.models import set_quick_state
        set_quick_state(song_id, None)
        from database.alignment import set_allin1_state
        set_allin1_state(song_id, None)
        if result.duration_secs is not None:
            update_song_duration(song_id, result.duration_secs)
        if result.source_url and result.source_url != row["source_url"]:
            _record_actual_source(song_id, row["source_url"], result.source_url)
        _record_provenance(song_id, row, result)
        return {"path": str(result.path)}

    update_song_error(song_id, "error_download",
                      "Download failed — no audio file was produced.")
    raise StageError("Download failed")


# ── Stem separation ───────────────────────────────────────────────────────────

def _mix_secs(path: Path) -> Optional[float]:
    """Length of a downloaded mix, an MP3 included, or None."""
    from downloader.download import _get_duration
    return _get_duration(path)


def _forget_old_audio(song_id: int, same_recording: bool) -> None:
    """The track's file holds other audio than its stems were made from."""
    from database.models import audio_replaced
    for p in audio_replaced(song_id, same_recording):
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            log.warning("could not delete the old stem %s", p)


def _audio_secs(path: Path) -> Optional[float]:
    """Length of an audio file from its header, or None. soundfile reads the
    header only; an MP3 it cannot open is simply left unmeasured."""
    try:
        import soundfile as sf
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        return None


def do_stems(song_id: int, on_progress: ProgressCb = None) -> dict:
    """Separate the track into its four htdemucs sources plus the summed
    instrumental (stems/separate.py). Stems tagged by anything other than
    ``separator_tag()`` were made by an older build and are re-separated."""
    from database import alignment
    from stems.separate import (demucs_threads, separate, separation_devices,
                                separator_tag)

    conn = get_conn()
    row = conn.execute(
        "SELECT id, title, artist, raw_path FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    existing_tags = {
        r["stem_type"]: r["separator"] for r in conn.execute(
            "SELECT stem_type, separator FROM stems WHERE song_id=?", (song_id,)
        ).fetchall()
    }
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")

    raw_path = Path(row["raw_path"]) if row["raw_path"] else None
    if not raw_path or not raw_path.exists():
        msg = "No downloaded audio for this track. Download it first."
        update_song_error(song_id, "error_stems", msg)
        raise StageError(msg)

    wanted_tag = separator_tag()
    prior_tag = existing_tags.get("vocals") or existing_tags.get("instrumental")
    # Files on disk are this song's stems only when its rows say so: a name alone
    # may be another upload's, or the audio's before it was replaced.
    from database.models import own_files
    own = own_files(song_id)
    force = (str(prior_tag) != wanted_tag
             or not {"vocals", "instrumental"} <= set(own))

    try:
        with _STAGE_GATES["stems"], _timed("stems", song_id,
                                           analyzer=wanted_tag) as tinfo:
            tinfo["audio_secs"] = _audio_secs(raw_path)
            # Demucs' threads come out of the one core budget
            # (analysis/threads.py), so analyses beside it never oversubscribe.
            from analysis.threads import hold
            # The Mac's GPU failing costs time, never the track: the next
            # engine separates it, with its own share of the budget.
            for dev in separation_devices():
                with hold(demucs_threads(dev), "demucs"):
                    stems = separate(
                        song_id=row["id"], title=row["title"], audio_path=raw_path,
                        artist=row["artist"] or "", on_progress=on_progress,
                        force=force, device=dev, own=own,
                    )
                if stems:
                    break
                if dev in ("mlx", "mps"):
                    log.warning("Separation on the Mac's GPU (%s) failed for song "
                                "%s; trying the next engine", dev, song_id)
            tinfo["failed"] = not stems
            if stems and stems.get("separator") is None:
                tinfo["grp"] = "stems.reused"
    except Exception as exc:  # noqa: BLE001
        log.exception("separate raised")
        msg = f"Separation error: {type(exc).__name__}: {exc}"
        update_song_error(song_id, "error_stems", msg)
        raise StageError(msg, _tb(exc))

    if not stems:
        update_song_error(song_id, "error_stems",
                          "Separation failed (the separator produced no stems)")
        raise StageError("Separation failed")

    # separator=None means the files on disk were reused → the tag is ours.
    tag = stems.get("separator") or wanted_tag
    alignment.set_live_pipeline(song_id, alignment.PIPELINE)
    alignment.set_allin1_state(song_id, None)       # new stems: allin1 is owed again
    written = {}
    for kind in ("vocals", "instrumental", "drums", "bass", "other"):
        path = stems.get(kind)
        if path:
            upsert_stem(song_id, kind, str(path), separator=tag)
            written[kind] = str(path)
    upsert_stem(song_id, "full", str(raw_path))
    update_song_status(song_id, "stemmed")
    return {**written, "separator": tag}


# ── Feature analysis ──────────────────────────────────────────────────────────

ESSENTIA_MISSING = ("The Essentia analyser is not installed. On a Mac or Linux, run "
                    "pip install -r requirements-essentia.txt; on Windows it "
                    "needs Docker or WSL2.")


def require_analyzer() -> None:
    """StageError when Essentia cannot run here. Never substitutes another
    analyser: the core columns of a library belong to one (readme §7)."""
    from analysis.essentia_groups import available
    if not available():
        raise StageError(ESSENTIA_MISSING)


# Essentia groups beyond the core four, per stem: the sung pitch only means
# something on an isolated vocal.
_ESSENTIA_EXTRA_STEPS = {"vocals": ("melody",), "full": ("effnet",)}

# What each separated stem is measured for. Its tempo, beat grid and key are
# the mix's (Demucs stems are sample-aligned, and the matcher reads the mix's
# anyway — matcher/match._with_full_bpm), so a stem runs no rhythm group and,
# instead of the full tonal group (four key profiles, tuning, chords), only
# "chroma": the per-frame HPCP the cut and the harmony measure read. Loudness,
# timbre and bands stay the stem's own, because that is what is heard layered.
_STEM_STEPS = {
    "vocals": ("loudness", "spectral", "chroma", "melody"),
    "instrumental": ("loudness", "spectral", "chroma"),
    "bass": ("chroma",),
}
# The mix's groups a stem's features row takes as its own.
_FROM_MIX = ("rhythm", "tonal")


def _run_essentia(song_id: int, stem_type: str, path: Path, key: Optional[str],
                  on_progress: ProgressCb, extra_steps: tuple = (),
                  frames_out: Optional[dict] = None,
                  force_steps: tuple = (),
                  only_steps: tuple = ()) -> tuple[dict, bool]:
    """Every Essentia group for one stem, cached. Returns (payloads, fully
    cached). Never raises: a failure is an empty result, which fails the stem
    (Retry re-runs it).

    ``frames_out``, when given, collects the per-frame matrices the tonal and
    spectral groups already compute (analysis/timeseries.py); ``force_steps``
    re-runs a cached step so they are produced at all; ``only_steps`` narrows
    the run to the groups a stem is analysed for (the bass: tonal alone)."""
    from analysis.cache import StepCache
    from analysis.essentia_groups import analyze_file_essentia
    from analysis.registry import ESSENTIA_STEP_GROUPS
    timings: dict = {}
    try:
        out = analyze_file_essentia(path, cache=StepCache(key, ESSENTIA_STEP_GROUPS),
                                    timings=timings, on_progress=on_progress,
                                    extra_steps=extra_steps, frames_out=frames_out,
                                    force_steps=force_steps, only_steps=only_steps)
    except Exception:  # noqa: BLE001
        log.exception("essentia analysis failed for %s/%s", song_id, stem_type)
        out = {}
    finally:
        _record_steps("essentia", song_id, timings, stem_type=stem_type,
                      analyzer="essentia")
    return out, bool(out) and "load" not in timings


def _analyze_stems(song_id: int, stem_paths: dict, stem_types, on_progress: ProgressCb,
                   stage_grp: str = "analysis", gate: str = "analysis") -> tuple:
    """Analyse the listed stems that exist on disk and write their features
    rows. Returns (analysed, failed) stem-type lists. Shared by the quick tier
    (the full mix only) and the full analysis (every stem).

    Each step, band occupancy and the residual vocal ratio are feature groups
    (analysis/registry.py) cached by the audio's content hash: a stem whose
    bytes, group versions and parameters are unchanged is re-projected from the
    cache without being decoded. The row written is the same either way."""
    from analysis.threads import cap_analysis_threads, hold
    cap = cap_analysis_threads()    # analysis/threads.py: per-worker BLAS cap
    from analysis import timeseries
    from analysis.cache import cached, content_hash
    from analysis.project import (core_from_essentia, essentia_core_complete,
                                  extras_from_essentia)
    from config import current_keep_frames
    from database import alignment
    from database.models import set_stem_content_hash, update_features_extras

    require_analyzer()

    analysed: list[str] = []
    failed: list[str] = []
    fully_cached = True
    mix_ess: dict = {}
    with _STAGE_GATES[gate], hold(cap, gate), _timed(stage_grp, song_id,
                                                     analyzer="essentia") as stage_info:
        present = [(t, Path(stem_paths[t])) for t in stem_types
                   if stem_paths.get(t) and Path(stem_paths[t]).exists()]

        def _measure(item: tuple) -> tuple:
            """What Essentia measures on one stem: its payloads, whether they
            were all cached, its frames, and the pipeline and key they are
            filed under."""
            stem_type, path = item
            if on_progress:
                on_progress(None, f"Analysing {stem_type} stem…")
            key = content_hash(path)
            if key:
                set_stem_content_hash(song_id, stem_type, key)

            frames_out: Optional[dict] = None
            pipeline = alignment.live_pipeline(song_id)
            # The quick tier keeps the mix's frames too: they depend on the mix
            # alone, so the full analysis then serves tonal and spectral from
            # the cache instead of decoding the mix and running both again,
            # and the provisional cut reads them instead of a librosa pass.
            want_frames = (stem_type in _FRAME_STEMS and current_keep_frames()
                           and (gate != "quick" or stem_type == "full"))
            stem_steps = _STEM_STEPS.get(stem_type)
            harmony_step = "chroma" if stem_steps else "tonal"
            force: tuple = ()
            if want_frames:
                frames_out = {}
                if not timeseries.have(song_id, stem_type, pipeline, key):
                    # The payloads may be cached while the sidecar is not on
                    # disk (a new install, a cleared ./data, frames switched
                    # back on). Re-run just the steps that carry frames;
                    # everything else still comes from the cache.
                    force = tuple(s for s in (harmony_step, "spectral")
                                  if not stem_steps or s in stem_steps)
            if stem_steps:
                extra: tuple = tuple(s for s in stem_steps if s not in
                                     ("rhythm", "tonal", "loudness", "spectral"))
                only = stem_steps
            elif gate == "quick":
                # The quick tier skips the extras (the tags): it exists to
                # put BPM and key in the library in seconds.
                extra, only = (), ()
            else:
                extra, only = _ESSENTIA_EXTRA_STEPS.get(stem_type, ()), ()
            ess, ess_cached = _run_essentia(
                song_id, stem_type, path, key, on_progress, extra,
                frames_out=frames_out, force_steps=force, only_steps=only)
            return ess, ess_cached, frames_out, pipeline, key

        # Measured side by side when Essentia has processes to run in and this
        # worker holds the cores for it; written below one at a time, in order,
        # because a stem's row takes the mix's tempo and key.
        from analysis import essentia_pool
        at_once = min(len(present), essentia_pool.stems_at_once())
        if at_once > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(at_once) as ex:
                measured = list(ex.map(_measure, present))
        else:
            measured = map(_measure, present)

        for (stem_type, path), (ess, ess_cached, frames_out, pipeline, key) in zip(
                present, measured):
            tonal_only = stem_type in _TONAL_ONLY_STEMS
            stem_steps = _STEM_STEPS.get(stem_type)
            if stem_type == "full":
                mix_ess = ess or {}
            fully_cached = fully_cached and ess_cached
            if frames_out:
                # The sung pitch rides along with the matrices that are
                # being written anyway. Melodia costs 6.9 s a track (204
                # uncached runs, 23.5 min over the 206-track library) and
                # its curve lived only in `feature_cache`, which readme §2
                # calls disposable — so a purge destroyed it, and the
                # register term (readme §9 item 8.3) is built from the
                # curve, not from the sections' summaries. Inside this
                # branch, never beside it: when the sidecar is already
                # current nothing forces the frame steps, `frames_out` is
                # empty, and an f0 added out here would write an f0-only
                # sidecar over a good one. Left as a list — frames_from
                # makes it a (1, n) float32 and resamples it onto the grid.
                if stem_type == "vocals":
                    mel = (ess or {}).get("melody") or {}
                    if mel.get("f0") and mel.get("step"):
                        frames_out["f0"] = [mel["f0"]]
                        frames_out["f0_step"] = float(mel["step"])
                try:
                    from analysis.essentia_groups import frames_from
                    built = frames_from(frames_out)
                    if built is not None:
                        timeseries.write(song_id, stem_type, pipeline, built, key)
                except Exception:  # noqa: BLE001 — frames are an optimisation
                    log.exception("frames sidecar failed for %s/%s",
                                  song_id, stem_type)
            if tonal_only:
                # Measured for its frames only: no features row, so no half-empty
                # row for the matcher's library z-scores to average over. When
                # the group failed it counts as neither analysed nor failed — a
                # track is fully analysed with or without a bass chroma.
                if ess:
                    analysed.append(stem_type)
                continue

            own = ess or {}
            if stem_steps:
                # The stem's tempo, grid and key are the mix's: read from this
                # pass, else from the cache (a stem re-analysed on its own).
                ess = {**own, **{g: (mix_ess.get(g) or _cached_mix_group(
                    stem_paths, g)) for g in _FROM_MIX}}
            if not essentia_core_complete(ess):
                # Never a half-filled row: the core columns are ranked against
                # the library (readme §7). Retry re-runs it.
                log.warning("essentia core incomplete for %s/%s", song_id, stem_type)
                failed.append(stem_type)
                fully_cached = False
                continue
            features = core_from_essentia(ess)
            # On the instrumental: how much of it is still voice. A bed that
            # still carries its own topline is not a usable bed, and nothing in
            # the four sub-scores can see that.
            try:
                from analysis.quality import residual_vocal_ratio

                if stem_type == "instrumental":
                    vocals = Path(stem_paths["vocals"]) if stem_paths.get("vocals") else None
                    rkey = _combo_key(_hash_inputs({"vocals": vocals, "bed": path}),
                                      required=("vocals", "bed"))
                    ratio, hit, _ms = cached(
                        "librosa.residual", rkey,
                        lambda v=vocals, p=path: residual_vocal_ratio(v, p))
                    features["residual_vocal_ratio"] = ratio
                    fully_cached = fully_cached and (hit or ratio is None)
            except Exception:  # noqa: BLE001
                log.exception("residual vocal ratio failed for %s/%s",
                              song_id, stem_type)
            upsert_features(song_id, stem_type, features.copy())
            # A stem's extras are its own measurements only: the mix's key
            # strength, tuning or chords would be the mix's, not the stem's.
            update_features_extras(song_id, stem_type, extras_from_essentia(
                own if stem_steps else ess, "essentia"))
            analysed.append(stem_type)
        stage_info["failed"] = not analysed
        if analysed and fully_cached:
            # Nothing was decoded or computed: a projection, not an analysis.
            stage_info["grp"] = f"{stage_grp}.cached"
    return analysed, failed


def _cached_mix_group(stem_paths: dict, group: str) -> Optional[dict]:
    """One of the mix's cached Essentia payloads (rhythm, tonal), or None."""
    fp = stem_paths.get("full")
    if not fp or not Path(fp).exists():
        return None
    from analysis.cache import content_hash, lookup
    from analysis.registry import GROUPS
    key = content_hash(Path(fp))
    hit = lookup(GROUPS[f"essentia.{group}"], key) if key else None
    return hit if isinstance(hit, dict) else None


def do_analyze(song_id: int, on_progress: ProgressCb = None) -> dict:
    """Analyse every stem on disk (_analyze_stems), mark the track analysed,
    then measure stem quality and rebuild the variant clusters."""
    conn = get_conn()
    row = conn.execute(
        "SELECT id, raw_path FROM songs WHERE id=?", (song_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")

    stem_paths = _stem_paths(song_id)
    if "full" not in stem_paths and row["raw_path"]:
        stem_paths["full"] = row["raw_path"]
    if not stem_paths:
        msg = "No audio for this track. Download (and separate) it first."
        update_song_error(song_id, "error_analysis", msg)
        raise StageError(msg)

    try:
        analysed, failed = _analyze_stems(song_id, stem_paths, _ANALYSIS_STEM_ORDER,
                                          on_progress)
    except StageError as exc:
        update_song_error(song_id, "error_analysis", str(exc))
        raise

    # A tonal-only stem writes no features row, so it cannot be the one stem
    # that makes a track analysed: `status` means the rows are there (readme
    # §7), and a track with a bass chroma and nothing else has none of them.
    if not [s for s in analysed if s not in _TONAL_ONLY_STEMS]:
        update_song_error(song_id, "error_analysis", "Analysis failed for every stem")
        raise StageError("Analysis failed for every stem")

    update_song_status(song_id, "analysed")

    # How well the separator did. On a first import the final sections do not
    # exist yet, so this is a no-op and the allin1 stage (or the fallback cut)
    # measures it; a re-analysis of a track with final sections measures here.
    try:
        _measure_stem_quality(song_id, stem_paths, on_progress)
    except Exception:  # noqa: BLE001
        log.exception("stem quality failed for %s", song_id)

    # The "sounds like" vector: copied out of the feature cache the analysis
    # just filled (or reused). Derived data, never fatal.
    try:
        from database.models import sync_embeddings
        sync_embeddings([song_id])
    except Exception:  # noqa: BLE001
        log.exception("embedding sync failed for %s", song_id)

    # Near-duplicate grouping (A.2). Needs the mean MFCC this stage just wrote,
    # so it runs here rather than at download. ONE track against the records
    # that normalise to the same work — not the whole library, which is what
    # this cost before: 627 rebuilds on the 206-track library at a 982 ms
    # median but a 5,343 ms mean, 18.4 s p90 and a 34.9 s worst run, 55.8 min
    # in total, growing with the library while the track does not.
    # Never fatal: a track without a cluster is one that might pair with its
    # own Extended Mix, not a failure.
    try:
        from matcher.dedup import assign_variant_cluster
        with _timed("dedup", song_id):
            assign_variant_cluster(song_id)
    except Exception:  # noqa: BLE001
        log.exception("variant clustering failed for %s", song_id)

    return {"analysed_stems": analysed, "failed_stems": failed}


# ── Structure detection (non-status-bearing) ──────────────────────────────────

def do_quick(song_id: int, on_progress: ProgressCb = None) -> dict:
    """The quick tier: analyse the downloaded mix and cut provisional sections
    from it, straight after download, instead of after Demucs (readme §9,
    phase 3). BPM, key, the waveform and a first structure are in the library
    within seconds; stems, the stem analysis and the final sections follow.

    Not status-bearing — ``status`` still means fully processed, so matching and
    everything that filters on 'analysed' are unchanged — but it records
    ``songs.quick_state``. Raises StageError when nothing could be measured;
    the pipeline treats that as non-fatal and carries on to stems.
    """
    from database.models import set_quick_state

    conn = get_conn()
    row = conn.execute("SELECT id, raw_path FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")
    raw = row["raw_path"]
    if not raw or not Path(raw).exists():
        set_quick_state(song_id, "failed")
        raise StageError("No downloaded audio for the quick analysis.")

    stem_paths = {**_stem_paths(song_id), "full": raw}
    analysed, _failed = _analyze_stems(song_id, stem_paths, ("full",), on_progress,
                                       stage_grp="quick", gate="quick")
    if not analysed:
        set_quick_state(song_id, "failed")
        raise StageError("Quick analysis failed for the mix")
    try:
        # The mix only, even when stems are on disk: before a re-separation or
        # a re-download they are the previous audio's, and the vocal melody the
        # final cut reads does not exist yet. Provisional sections are stale as
        # soon as a vocal stem exists, so the full analysis re-cuts them.
        result = do_structure(song_id, on_progress, gate="quick", use_stems=False)
    except StageError as exc:
        # BPM and key landed; a track too short to segment is still useful.
        log.info("quick structure for song %s: %s", song_id, exc)
        result = {"section_count": 0}
    set_quick_state(song_id, "done")
    return {"analysed": analysed, "sections": result.get("section_count", 0)}


def _load_frames(song_id: int, pipeline: Optional[str] = None,
                 stem_types: Optional[tuple] = None):
    """(TrackFrames, cache-key fragment) for this song's pipeline (its live
    one when not named), or (None, None).

    The per-frame matrices the analysis stage kept (analysis/timeseries.py).
    The fragment is part of the structure cache key: a cut made from decoded
    librosa transforms and one made from the stored frames are different
    answers and must not share a row. Without a sidecar for the full mix there
    is nothing to cut from, so the librosa path runs exactly as before.

    Never raises: frames are an optimisation, and a cut is not worth failing
    over.
    """
    try:
        from analysis import timeseries
        from database import alignment

        pipeline = pipeline or alignment.live_pipeline(song_id)
        loaded = (timeseries.load_track(song_id, pipeline) if stem_types is None
                  else timeseries.load_track(song_id, pipeline, stem_types=stem_types))
        if loaded.stems.get("full") is None:
            return None, None
        return loaded, f"{timeseries.VERSION}:" + ",".join(sorted(loaded.stems))
    except Exception:  # noqa: BLE001
        log.exception("could not load the frame sidecars for song %s", song_id)
        return None, None


def do_structure(song_id: int, on_progress: ProgressCb = None,
                 gate: str = "analysis", use_stems: bool = True) -> dict:
    from analysis.structure import detect_sections

    conn = get_conn()
    row = conn.execute("SELECT id, raw_path FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")

    stem_paths = _stem_paths(song_id)
    full_fp = stem_paths.get("full") or row["raw_path"]
    if not full_fp or not Path(full_fp).exists():
        raise StageError("No audio for this track. Download it first.")

    # Harmony is measured per stem (P0.2), so hand structure detection every
    # stem it can use: the vocal for what is sung, the instrumental for what is
    # played under it, and the dedicated bass stem for root-clash detection when
    # four-stem separation ran. Each is optional and falls back to the full mix.
    def _stem(name: str) -> Optional[Path]:
        if not use_stems:
            return None
        fp = stem_paths.get(name, "")
        return Path(fp) if fp and Path(fp).exists() else None

    # Cached as one group over all four inputs: a re-separated stem, a changed
    # mix or a structure version bump recomputes; anything else re-projects.
    inputs = {"full": Path(full_fp), "vocals": _stem("vocals"),
              "instrumental": _stem("instrumental"), "bass": _stem("bass")}
    hashes = _hash_inputs(inputs)

    # Sections sit on the Essentia beat grid — the one the track's features
    # row carries. Without it (not measured yet) the cut beat-tracks with
    # librosa: "librosa.structure", keyed apart.
    group, grid, analyzer = "librosa.structure", None, "librosa"
    if hashes.get("full") not in (None, "!"):
        import hashlib
        import json
        from analysis.cache import lookup
        from analysis.registry import GROUPS
        rh = lookup(GROUPS["essentia.rhythm"], hashes["full"])
        if rh and rh.get("beat_times"):
            grid = {"beat_times": rh["beat_times"], "bpm": rh.get("bpm"),
                    "beat_phase": rh.get("beat_phase")}
            group, analyzer = "essentia.structure", "essentia"
            hashes["grid"] = hashlib.blake2b(
                json.dumps(grid, sort_keys=True).encode("utf-8"), digest_size=16).hexdigest()
    # The vocal stem's sung pitch, when the Essentia analyser measured it:
    # sections then carry their sung range. Part of the key, so sections cut
    # before the melody existed are re-cut once it does.
    melody = None
    if hashes.get("vocals") not in (None, "!"):
        from analysis.cache import lookup
        from analysis.registry import GROUPS
        mel_group = GROUPS["essentia.melody"]
        mel = lookup(mel_group, hashes["vocals"])
        if mel and mel.get("f0"):
            melody = {"step": mel.get("step"), "f0": mel["f0"]}
            hashes["melody"] = f"{mel_group.version}:{mel_group.params_hash()}"
    # The stored per-frame matrices, but only with a beat grid to cut them on:
    # the stored path has no signal to beat-track, so it refuses rather than
    # decoding. No grid therefore means the librosa path — and
    # `hashes["frames"]` is absent, so the two never share a row.
    # The quick tier (use_stems=False) reads the mix's frames alone: stem
    # sidecars on disk may be the previous audio's.
    if grid:
        track_frames, frames_key = _load_frames(
            song_id, stem_types=None if use_stems else ("full",))
    else:
        track_frames, frames_key = None, None
    if frames_key:
        hashes["frames"] = frames_key
    key = _combo_key(hashes, required=("full",))

    timings: dict = {}
    try:
        from analysis.cache import cached
        # Shares the analysis gate — structure is the same librosa-bound work —
        # or the quick tier's, when it runs there.
        from analysis.threads import hold, worker_thread_cap
        with _STAGE_GATES[gate], hold(worker_thread_cap(), "structure"), \
                _timed("structure", song_id, analyzer=analyzer) as tinfo:
            # [] is detect_sections' "found nothing": never cached.
            sections, hit, _ms = cached(group, key, lambda: detect_sections(
                inputs["full"], inputs["vocals"],
                inst_path=inputs["instrumental"], bass_path=inputs["bass"],
                on_progress=on_progress, timings=timings, grid=grid, melody=melody,
                frames=track_frames,
            ) or None)
            sections = sections or []
            tinfo["audio_secs"] = timings.get("audio_secs")
            tinfo["failed"] = not sections
            if hit:
                tinfo["grp"] = "structure.cached"
    except Exception as exc:  # noqa: BLE001
        log.exception("detect_sections raised")
        raise StageError(
            f"Structure detection error: {type(exc).__name__}: {exc}", _tb(exc))
    finally:
        _record_steps("structure", song_id, timings, analyzer=analyzer)

    if not sections:
        raise StageError("Structure detection found no sections (track may be too short)")

    # Without a vocal stem there is no vocal presence to label by: these are
    # the quick tier's provisional sections, re-cut once the stems exist.
    provisional = inputs["vocals"] is None
    sections = [{**sec, "provisional": provisional} for sec in sections]
    replace_sections(song_id, sections)
    if not provisional:
        # The vocal's phrase starts on this cut's bar lines (the allin1 stage
        # stores its own on allin1's): what places a vocal on a bed downbeat.
        store_phrases(song_id, inputs["vocals"], "essentia",
                      sorted({t for s in sections for t in (s.get("downbeats") or [])}),
                      sorted({t for s in sections for t in (s.get("beat_times") or [])}))
    if provisional:
        # The quick tier: no stems yet, so no stem hooks to cut and no
        # separation to measure. The final sections do both.
        return {"section_count": len(sections), "hooks": {}, "clips": {}}
    out = _after_final_sections(song_id, stem_paths, on_progress, sections)
    return {"section_count": len(sections), **out}


def _after_final_sections(song_id: int, stem_paths: dict,
                          on_progress: ProgressCb = None,
                          sections: Optional[list] = None) -> dict:
    """What waits for a track's final sections (allin1's, or the fallback
    cut's): the stem quality — whose noise floor is read in the sections with
    no voice — and the preview hooks, picked and cut so the first preview is
    instant. Never raises."""
    from database.models import get_sections
    if sections is None:
        sections = get_sections(song_id)
    try:
        _measure_stem_quality(song_id, stem_paths, on_progress, sections=sections)
    except Exception:  # noqa: BLE001
        log.exception("stem quality failed for %s", song_id)
    hooks = _persist_hooks(song_id, sections)
    # Cut the clips now so they are warm before the user reaches the ranked list
    # — a cold hook is the difference between an instant preview and a stall.
    # force: _persist_hooks has just moved the hook window, and the clip cache is
    # keyed by (song, stem), so without it a re-run keeps the previous 16 bars.
    clips = {}
    try:
        # Lazy outside the library's top pairs (hook_worker.warm_or_defer_hooks):
        # a deferred cut is timed as hooks.deferred, so the Queue can count it.
        from api.workers.hook_worker import warm_or_defer_hooks
        with _timed("hooks", song_id) as tinfo:
            clips = warm_or_defer_hooks(song_id)
            if clips.get("deferred"):
                tinfo["grp"] = "hooks.deferred"
    except Exception:  # noqa: BLE001
        log.exception("hook clips failed for %s", song_id)
    return {"hooks": hooks, "clips": clips}


# ── Vocal phrases (readme §5.5) ───────────────────────────────────────────────

def store_phrases(song_id: int, vocals_path: Optional[Path], grid_source: str,
                  downbeats, beats, grid_key: Optional[str] = None) -> int:
    """Detect the vocal stem's phrase starts on one bar grid and store them for
    the song's live pipeline. Cached as ``vocal.phrases`` over the vocal stem
    and the grid; never raises (phrases refine placement, they gate nothing on
    their own). Returns how many were stored."""
    try:
        if not vocals_path or not Path(vocals_path).exists() or not downbeats:
            return 0
        import hashlib
        import json

        from analysis.cache import cached, lookup
        from analysis.phrases import VERSION, detect_phrases
        from analysis.registry import GROUPS
        from config import (HOP_LENGTH, PHRASE_MIN_SUNG_SECS,
                            PHRASE_PICKUP_MAX_BEATS, SAMPLE_RATE, current_float)
        from database import alignment

        hashes = _hash_inputs({"vocals": Path(vocals_path)})
        hashes["grid"] = grid_key or hashlib.blake2b(
            json.dumps([list(downbeats), list(beats or [])]).encode("utf-8"),
            digest_size=16).hexdigest()
        melody = None
        if hashes.get("vocals") not in (None, "!"):
            mel = lookup(GROUPS["essentia.melody"], hashes["vocals"])
            if mel and mel.get("f0"):
                melody = {"step": mel.get("step"), "f0": mel["f0"]}
                hashes["melody"] = "1"
        key = _combo_key(hashes, required=("vocals", "grid"))

        def _compute():
            from analysis import frames
            from analysis.decode import load_mono
            from analysis.vocals import active_frames
            yv = load_mono(Path(vocals_path), sr=SAMPLE_RATE)
            active = active_frames(frames.rms(yv, HOP_LENGTH)[0])
            return {"phrases": detect_phrases(
                active, HOP_LENGTH / SAMPLE_RATE, downbeats, beats,
                gap_secs=current_float("phrase_gap_secs"),
                min_sung_secs=PHRASE_MIN_SUNG_SECS,
                pickup_max_beats=PHRASE_PICKUP_MAX_BEATS, melody=melody)}

        with _timed("phrases", song_id, analyzer=grid_source) as tinfo:
            out, hit, _ms = cached("vocal.phrases", key, _compute)
            if hit:
                tinfo["grp"] = "phrases.cached"
        phrases = (out or {}).get("phrases") or []
        alignment.replace_vocal_phrases(
            song_id, alignment.live_pipeline(song_id), grid_source, phrases,
            content_hash=key, version=VERSION)
        return len(phrases)
    except Exception:  # noqa: BLE001
        log.exception("phrase detection failed for song %s (%s grid)", song_id, grid_source)
        return 0


# ── allin1 (readme §5.5) ──────────────────────────────────────────────────────

ALLIN1_RETRIES = 1


def allin1_cannot_help(song_id: int, db_path=None) -> Optional[str]:
    """Why allin1 could not change this track's pairs, or None when it can.

    Its sections only matter through a usable vocal section or a usable bed
    section, and both stand on a stem the matcher will use: the vocal stem
    at or above `stem_quality_min` for the vocal side, the instrumental for
    the bed side. Skipped only when BOTH stems are measured and BOTH are
    under the minimum — unmeasured quality is never bad (§5), a single usable
    stem is enough, and the minimum at 0 skips nothing. The quality is the
    first cut's (§5.3: measured once final sections exist), and the track
    keeps that cut's sections whatever happens here."""
    from config import current_float
    qmin = current_float("stem_quality_min")
    if not qmin or qmin <= 0:
        return None
    from database import models as _models     # resolved per call
    conn = _models.get_conn(db_path) if db_path is not None else _models.get_conn()
    try:
        q = {r["stem_type"]: r["quality"] for r in conn.execute(
            "SELECT stem_type, quality FROM stems WHERE song_id=? "
            "AND stem_type IN ('vocals', 'instrumental')", (song_id,))}
    finally:
        conn.close()
    v, i = q.get("vocals"), q.get("instrumental")
    if v is None or i is None or v >= qmin or i >= qmin:
        return None
    return (f"vocal stem quality {v:.2f} and instrumental {i:.2f} are both "
            f"under stem_quality_min {qmin:.2f}")


def do_allin1(song_id: int, on_progress: ProgressCb = None,
              yield_to_stems: bool = False, force: bool = False) -> dict:
    """Beats, downbeats and labelled sections from allin1 for the live
    pipeline's audio; then the sections measured as the Essentia cut is
    (sections_allin1) and the vocal phrases on allin1's bar grid.

    Not status-bearing. Records ``songs.allin1_state``: done | skipped (too
    long — a DJ set — or no usable stem, allin1_cannot_help; ``force`` runs
    it anyway) | failed (raises StageError; the pipeline treats it as
    non-fatal and the track keeps its Essentia sections). One automatic retry
    before failing. Shares the stems gate, so it never runs beside Demucs."""
    from analysis import allin1_runner as runner
    from analysis.cache import cached
    from config import (current_allin1_device, current_float, current_int,
                        current_keep_analysis_stems)
    from database import alignment

    conn = get_conn()
    row = conn.execute("SELECT id, raw_path, duration_secs FROM songs WHERE id=?",
                       (song_id,)).fetchone()
    conn.close()
    if not row:
        raise StageError(f"Song {song_id} not found")
    pipeline = alignment.live_pipeline(song_id)
    stem_paths = _stem_paths(song_id)
    full_fp = stem_paths.get("full") or row["raw_path"]
    if not full_fp or not Path(full_fp).exists():
        alignment.set_allin1_state(song_id, "failed", "No audio")
        raise StageError("No audio for allin1. Download it first.")
    full = Path(full_fp)

    secs = row["duration_secs"] or _audio_secs(full)
    max_secs = current_float("allin1_max_secs")
    if secs and secs > max_secs:
        msg = (f"{alignment.ALLIN1_SKIP_TOO_LONG}: {secs / 60:.0f} min is over "
               f"allin1_max_secs ({max_secs / 60:.0f} min) — a set, not a track?")
        alignment.set_allin1_state(song_id, "skipped", msg)
        return {"skipped": msg}

    unusable = allin1_cannot_help(song_id)
    if unusable and not force:
        msg = f"{alignment.ALLIN1_SKIP_UNUSABLE}: {unusable}"
        alignment.set_allin1_state(song_id, "skipped", msg)
        return {"skipped": msg}

    why = runner.missing()
    if why:
        alignment.set_allin1_state(song_id, "failed", why)
        raise StageError(why)

    def _p(kind):
        fp = stem_paths.get(kind)
        return Path(fp) if fp and Path(fp).exists() else None

    sources = {k: _p(k) for k in runner.SOURCES}
    have4 = all(sources.values())
    inputs = {"full": full, **(sources if have4 else {})}
    hashes = _hash_inputs(inputs)
    hashes["demix"] = "pipeline" if have4 else "allin1"
    key = _combo_key(hashes, required=("full",))
    demixed_by = "pipeline" if have4 else "allin1"
    if on_progress:
        on_progress(5, "allin1: beats, downbeats, sections…" if have4 else
                    "allin1: separating its own 4 stems (no 4-stem set here)…")

    timings: dict = {}
    peak = {"mb": None}

    def _compute():
        # Refuse rather than OOM the server (Phase 6): checked on a miss only.
        why_not = runner.over_budget(secs, current_int("allin1_mem_budget_mb"))
        if why_not:
            raise MemoryError(why_not)
        last = None
        for attempt in range(ALLIN1_RETRIES + 1):
            # The retry is on the torch engine: when the Mac's GPU one failed, a
            # second go at it would most likely fail the same way.
            device = current_allin1_device()
            if attempt and not runner.missing_torch():
                device = "cpu" if device == "mps" else device
            threads = runner.threads(device)
            try:
                from analysis.threads import hold
                with hold(threads, "allin1"), runner.PeakRss() as rss:
                    t0 = time.perf_counter()
                    result = runner.run(full, sources if have4 else None,
                                        device=device, timings=timings,
                                        threads=threads)
                    ms = (time.perf_counter() - t0) * 1000.0
                    summary = runner.summarise(result, content_hash=key,
                                               demixed_by=demixed_by, ms=ms)
                    del result
                peak["mb"] = rss.peak_mb
                return runner.to_cache(summary)
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("allin1 attempt %d failed for song %s: %s",
                            attempt + 1, song_id, exc)
        raise last

    from contextlib import ExitStack

    from config import ALLIN1_PARALLEL
    if yield_to_stems and not ALLIN1_PARALLEL:
        _wait_for_stems_queue(on_progress)
    try:
        with ExitStack() as gates:
            # Beside Demucs only when allin1_parallel is on (config.py).
            if not ALLIN1_PARALLEL:
                gates.enter_context(_STAGE_GATES["stems"])
            gates.enter_context(_STAGE_GATES["allin1"])
            tinfo = gates.enter_context(_timed("allin1", song_id, analyzer="allin1"))
            tinfo["audio_secs"] = secs
            payload, hit, _ms = cached("allin1.analysis", key, _compute)
            if hit:
                tinfo["grp"] = "allin1.cached"
            tinfo["peak_mb"] = peak["mb"]
    except Exception as exc:  # noqa: BLE001
        log.exception("allin1 failed for song %s", song_id)
        msg = f"allin1 error: {type(exc).__name__}: {exc}"
        alignment.set_allin1_state(song_id, "failed", msg)
        raise StageError(msg, _tb(exc))
    finally:
        _record_steps("allin1", song_id, timings, analyzer="allin1")

    budget = current_int("allin1_mem_budget_mb")
    if peak["mb"] and peak["mb"] > budget:
        log.warning("allin1 on song %s peaked at %.0f MB, over the %d MB budget",
                    song_id, peak["mb"], budget)
    summary = runner.from_cache(payload)
    alignment.store_allin1(song_id, pipeline, summary)
    if on_progress:
        on_progress(70, "allin1: measuring its sections…")

    n_sections = _allin1_sections(song_id, pipeline, stem_paths, full, summary, key)
    n_phrases = store_phrases(song_id, _p("vocals"), "allin1", summary["downbeats"],
                              summary["beats"], grid_key=key)

    if n_sections:
        _after_final_sections(song_id, stem_paths, on_progress)

    if pipeline == "unified_4stem" and not current_keep_analysis_stems():
        _drop_analysis_sources(song_id, stem_paths)

    alignment.set_allin1_state(song_id, "done")
    return {"bpm": summary.get("bpm"), "downbeats": len(summary["downbeats"]),
            "sections": n_sections, "phrases": n_phrases, "cached": hit,
            "peak_mb": peak["mb"]}


def _wait_for_stems_queue(on_progress: ProgressCb = None,
                          poll_secs: float = 5.0) -> None:
    """Hold a backfill allin1 run while separations are waiting: allin1 and
    Demucs share one gate, so a refinement taking it would delay another
    track's first pairs by the length of an allin1 run (pairs first)."""
    from api import queue_runner
    while queue_runner.waiting("stems") > 0:
        if on_progress:
            on_progress(None, "allin1: waiting for the import's separations…")
        time.sleep(poll_secs)


def _allin1_sections(song_id: int, pipeline: str, stem_paths: dict, full: Path,
                     summary: dict, a1_key: Optional[str]) -> int:
    """allin1's segments measured by detect_sections' per-section code, cached
    as allin1.structure. 0 (and nothing written) when it finds nothing."""
    from analysis.cache import cached
    from analysis.structure import detect_sections
    from database import alignment

    def _p(kind):
        fp = stem_paths.get(kind)
        return Path(fp) if fp and Path(fp).exists() else None

    inputs = {"full": full, "vocals": _p("vocals"), "instrumental": _p("instrumental"),
              "bass": _p("bass")}
    hashes = _hash_inputs(inputs)
    hashes["allin1"] = a1_key
    track_frames, frames_key = _load_frames(song_id, pipeline)
    if frames_key:
        hashes["frames"] = frames_key
    key = _combo_key(hashes, required=("full", "allin1"))
    grid = {"beat_times": summary["beats"], "bpm": summary.get("bpm"),
            "beat_phase": None, "downbeats": summary["downbeats"]}
    timings: dict = {}
    with _timed("structure", song_id, analyzer="allin1") as tinfo:
        sections, hit, _ms = cached("allin1.structure", key, lambda: detect_sections(
            inputs["full"], inputs["vocals"], inst_path=inputs["instrumental"],
            bass_path=inputs["bass"], timings=timings, grid=grid,
            fixed_segments=summary["segments"], frames=track_frames) or None)
        if hit:
            tinfo["grp"] = "structure.cached"
    _record_steps("allin1.structure", song_id, timings, analyzer="allin1")
    sections = sections or []
    if not sections:
        return 0
    # Each section's grid confidence: allin1's mean downbeat activation inside it.
    conf = summary.get("downbeat_conf") or []
    dbs = summary.get("downbeats") or []
    for sec in sections:
        vals = [c for t, c in zip(dbs, conf)
                if sec["start_sec"] - 1e-3 <= t < sec["end_sec"] and c == c]
        sec["downbeat_conf"] = round(sum(vals) / len(vals), 4) if vals else None
        sec["provisional"] = inputs["vocals"] is None
    alignment.replace_allin1_sections(song_id, pipeline, sections)
    return len(sections)


def _drop_analysis_sources(song_id: int, stem_paths: dict) -> None:
    """keep_analysis_stems = off: delete drums/bass/other once allin1 has
    stored its result. Only files under the stems tree; the playback stems
    (vocals, instrumental) are never touched."""
    from config import STEMS_DIR
    conn = get_conn()
    try:
        for kind in ("drums", "bass", "other"):
            fp = stem_paths.get(kind)
            if not fp:
                continue
            p = Path(fp)
            try:
                p.resolve().relative_to(STEMS_DIR.resolve())
            except ValueError:
                continue
            p.unlink(missing_ok=True)
            conn.execute("DELETE FROM stems WHERE song_id=? AND stem_type=?",
                         (song_id, kind))
        conn.commit()
    finally:
        conn.close()


# Which stem each hook role previews. The vocal hook is cut from the vocal stem
# and the bed hook from the instrumental, so each is rendered from the audio it
# will actually be heard in.
_HOOK_ROLE_STEMS = (("vocal", "vocals"), ("bed", "instrumental"))


def _persist_hooks(song_id: int, sections: list) -> dict:
    """Pick and store the previewable 16 bars for each role (T1.5).

    Runs here rather than in the analysis stage because it needs sections. Never
    raises: a track without a hook is a slow preview, not a failed pipeline, and
    do_structure has already done the expensive work by this point.
    """
    from analysis.hooks import pick_hook
    from database.models import get_features_for_song, update_hook

    out = {}
    for role, stem in _HOOK_ROLE_STEMS:
        try:
            feat = get_features_for_song(song_id, stem) \
                or get_features_for_song(song_id, "full")
            if not feat:
                continue
            hook = pick_hook(sections, feat, role=role)
            if hook and update_hook(song_id, stem, hook):
                out[role] = [hook["hook_start"], hook["hook_end"]]
        except Exception:  # noqa: BLE001
            log.exception("hook selection failed for song %s stem %s", song_id, stem)
    return out


def _measure_stem_quality(song_id: int, stem_paths: Optional[dict] = None,
                          on_progress: ProgressCb = None,
                          sections: Optional[list] = None) -> bool:
    """Score the vocal and instrumental stems' separation quality and store it
    on their stems rows. Returns whether it ran.

    Measured once the track's FINAL sections exist (allin1's or the fallback
    cut's): the noise floor is read in the sections with no voice in them, and
    the quick tier's provisional sections carry no vocal presence, so measuring
    any earlier silently skipped it. Only vocals and instrumental are scored —
    nothing reads the drums/bass/other numbers. Each stem's result is a cached
    group over the stem, the mix, its complement and the quiet windows.

    Not status-bearing and never fatal: a stem with no quality number is one the
    hard filter will not demote, which is the safe direction.
    """
    import hashlib
    import json

    from analysis.cache import cached
    from analysis.quality import quiet_windows_for, stem_quality
    from database.models import get_sections, update_stem_quality

    stem_paths = stem_paths if stem_paths is not None else _stem_paths(song_id)
    full = stem_paths.get("full")
    if not full or not Path(full).exists():
        return False
    if sections is None:
        sections = get_sections(song_id)
    if not sections or any(s.get("provisional") for s in sections):
        return False
    quiet = quiet_windows_for(sections)
    quiet_key = hashlib.blake2b(json.dumps(quiet).encode("utf-8"),
                                digest_size=8).hexdigest()

    complements = {"vocals": "instrumental", "instrumental": "vocals"}
    ran = False
    with _timed("quality", song_id, analyzer=ANALYZER):
        for stem_type, other_type in complements.items():
            fp = stem_paths.get(stem_type)
            if not fp or not Path(fp).exists():
                continue
            if on_progress:
                on_progress(None, f"Measuring {stem_type} stem quality…")
            other = stem_paths.get(other_type)
            other_p = Path(other) if other and Path(other).exists() else None
            # Only a vocal stem has a defensible "should be silent" region.
            windows = quiet if stem_type == "vocals" else None
            hashes = _hash_inputs({"stem": Path(fp), "full": Path(full),
                                   "other": other_p})
            if windows:
                hashes["quiet"] = quiet_key
            key = _combo_key(hashes, required=("stem", "full"))
            metrics, _hit, _ms = cached(
                "librosa.quality", key,
                lambda p=Path(fp), o=other_p, w=windows: stem_quality(
                    p, Path(full), other_path=o, quiet_windows=w))
            if metrics:
                update_stem_quality(song_id, stem_type, metrics)
                ran = True
    return ran
