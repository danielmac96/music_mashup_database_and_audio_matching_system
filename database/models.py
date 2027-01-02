"""
database/models.py — every query, over raw sqlite3.

The schema itself is database/schema.sql, applied by database/schema.py the
first time a path is opened (get_conn). Tables are described in readme §6.
"""
from typing import Optional, List, Dict, Sequence, Iterable, Tuple
import contextlib
import re
import sqlite3
import json
from pathlib import Path

from database import arrays
from config import (
    AUTO_LINK_MIN_ARTIST, AUTO_LINK_MIN_DURATION, AUTO_LINK_MIN_SCORE,
    DB_PATH, format_duration,
)


# ── Connection helper ─────────────────────────────────────────────────────────

# Paths whose schema has already been checked this process. get_conn is called
# for every query, so the migration check runs once per path.
# (A deleted DB file — e.g. cli --reset — re-initializes because the file
# existence check below fails.)
_INITIALIZED_PATHS: set = set()


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open the DB, creating the file and tables if they do not exist yet."""
    key = str(db_path)
    needs_init = key not in _INITIALIZED_PATHS or not db_path.exists()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    if needs_init:
        # A migration that raises must not leave this connection open: it holds a
        # write lock, so every later attempt — including the retry that would fix
        # things — fails with "database is locked" instead of the real error.
        try:
            from database import schema
            schema.apply(conn)            # database/schema.py owns the sequence
        except BaseException:
            conn.rollback()
            conn.close()
            raise
        _INITIALIZED_PATHS.add(key)
    conn.execute("PRAGMA journal_mode=WAL")
    # With parallel pipeline stages writing concurrently, a writer can briefly
    # hold the lock; wait instead of raising 'database is locked' immediately.
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextlib.contextmanager
def connection(db_path: Path = DB_PATH):
    """One connection for a whole batch: commits on a clean exit, rolls back on
    an exception, always closes.

    Every helper here opens and commits its own connection, and that is
    deliberate — SQLite has one writer, and a caller sitting on an uncommitted
    UPDATE while a helper opens its own connection is what made ingesting a
    206-track mix save one track and answer 500 forever (readme §7). This does
    not change that rule; it gives a batch path a way to be the owner. Pass the
    yielded connection to the helpers that accept one (`conn=`) and they will
    use it and leave the commit to this block.

    The convention every such helper follows: given a `conn`, it never commits
    and never opens another connection — the caller owns the transaction; with
    `conn=None` it behaves as it always did (open, write, commit, close).

    Measured: opening a connection and its three PRAGMAs costs 1.97 ms against
    0.03 ms on an open one, so a 200-row import was spending over a second
    inside sqlite3.connect.

    Never hold one of these across a call that opens its own connection — that
    is the same deadlock, dressed differently. Everything inside the block
    commits or rolls back together, so a batch that must keep its finished rows
    when a later one fails needs a block per unit, not one around the lot.
    """
    conn = get_conn(db_path)
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


# A length at or under this is a Go+ preview's, not the record's. Mirrors
# downloader.download.PREVIEW_MAX_SECS (a test pins the two), duplicated so the
# database layer does not import the downloader.
_PREVIEW_MAX_SECS = 35

# SQL: a row whose SoundCloud link a download fallback has already overwritten —
# a SoundCloud track id (all digits; YouTube ids are not) or SoundCloud artwork,
# but YouTube audio. Its original link and length are unknown until re-fetched.
SC_LINK_OVERWRITTEN_SQL = """source = 'youtube' AND (
       (COALESCE(track_id, '') != '' AND track_id NOT GLOB '*[^0-9]*')
    OR COALESCE(thumbnail, '') LIKE '%sndcdn.com%')"""


# The `features` values that live in `feature_arrays` (database/arrays.py), not
# in a column. `upsert_features` pops them; `get_features_for_song` puts them
# back.
_FEATURES_ARRAY_KEYS = ("beat_times", "waveform_rms")

# What the pair scorer, the learned model's features and the dedup pass actually
# read. Projecting to this instead of `f.*` keeps the scan to the scalar columns
# (measured on 204 rows: 52.8 ms with the arrays in the row). The three spectral
# scalars are here for `matcher/features.pair_features`, which the learned-model
# path and the dataset builder call on these same rows.
FEATURES_SCORING_COLUMNS = (
    "song_id", "stem_type", "bpm", "bpm_confidence", "key", "mode", "camelot",
    "key_confidence", "loudness_rms", "energy", "mfcc_json", "band_energy_json",
    "beat_phase", "residual_vocal_ratio", "analyzer",
    "spectral_centroid", "spectral_rolloff", "zero_crossing_rate",
)


# Effort columns, in the order candidate_row binds them.
EFFORT_COLUMNS = (
    "score_effort", "effort_stretch", "effort_pitch",
    "effort_tempo_fold", "effort_grid", "effort_key_certainty",
    "effort_downbeat",
)

# Phase E harmony columns, in the order candidate_row binds them.
HARMONY_COLUMNS = ("harmonic_shift", "harmonic_confidence", "bass_clash")


def init_db(db_path: Path = DB_PATH) -> Path:
    """Ensure the database file exists and the schema is up to date."""
    conn = get_conn(db_path)
    conn.close()
    return db_path


def is_trusted_link(resolve_status: Optional[str],
                    resolve_score: Optional[float],
                    resolve_duration_secs: Optional[float],
                    resolve_artist_score: Optional[float] = None) -> bool:
    """Whether a mix_track's link is trustworthy enough to become a training
    positive.

    Manual links, page-scraped links (the exact URL 1001tracklists attributes to
    the track), and already-ingested tracks are trusted outright (a human chose
    them, the page vouches for them, or they made it through ingest), as are rows
    matched by name to exactly one library song (``library``). An auto-linked
    track (search) is trusted only when its match score clears AUTO_LINK_MIN_SCORE,
    its resolved upload is a full track rather than a ~30s Go+ preview
    (AUTO_LINK_MIN_DURATION), and the artist actually appears in the hit
    (AUTO_LINK_MIN_ARTIST) — a strong title-only match against a different artist
    is the mislink this last check exists to catch. ``resolve_artist_score`` is
    None for rows linked before that column existed, which skips the artist check
    rather than retroactively distrusting them. Everything else (unresolved,
    failed, low-confidence auto) is excluded from training but stays usable for
    ingest."""
    status = (resolve_status or "").lower()
    if status in ("manual", "resolved", "scraped", "library"):
        return True
    if status == "auto":
        score = resolve_score if resolve_score is not None else 0.0
        dur = resolve_duration_secs if resolve_duration_secs is not None else 0.0
        if resolve_artist_score is not None and resolve_artist_score < AUTO_LINK_MIN_ARTIST:
            return False
        return score >= AUTO_LINK_MIN_SCORE and dur >= AUTO_LINK_MIN_DURATION
    return False


# ── CRUD helpers ──────────────────────────────────────────────────────────────

def upsert_song(
    title: str,
    artist: str = "",
    source_url: str = "",
    duration_secs: float = 0,
    genre: str = "",
    raw_path: str = "",
    status: str = "queued",
    *,
    artist_id: str = "",
    track_id: str = "",
    duration_str: str = "",
    upload_date: str = "",
    likes: int = 0,
    reposts: int = 0,
    comments: int = 0,
    plays: int = 0,
    thumbnail: str = "",
    metadata_partial: int = 0,
    tags: str = "",
    release_year: int = 0,
    source: str = "",
    origin_url: str = "",
    origin_duration_secs: Optional[float] = None,
    db_path: Path = DB_PATH,
    conn: Optional[sqlite3.Connection] = None,
) -> int:
    """Insert or update a song row. Returns the song id.

    `conn` joins the caller's transaction (`connection()`): the row is written
    and its id read back on that connection — a fresh row's id is visible
    before any commit — and nothing is committed or closed. With none, it
    opens, commits and closes its own, as ever.

    `metadata_partial=1` marks rows seeded from a flat playlist enumerate where
    full per-track enrichment failed. On re-upsert, the flag can only be cleared
    (partial → full), never re-raised, so an already-enriched row is not downgraded
    by a later flat-only save.

    `origin_url` / `origin_duration_secs` default to the link being saved and its
    length (unless that is a preview's). They are written once: a re-upsert
    never replaces them, because they are what a substitute download is checked
    against."""
    # Derive release_year at insert time — the migration-time backfill only runs
    # on the first open of a DB path per process, so rows inserted after that
    # would otherwise sit at 0 until the next restart.
    if not release_year and len(upload_date) >= 4 and upload_date[:4].isdigit():
        release_year = int(upload_date[:4])
    origin_url = origin_url or source_url
    if origin_duration_secs is None and (duration_secs or 0) > _PREVIEW_MAX_SECS:
        origin_duration_secs = float(duration_secs)
    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO songs (
                   title, artist, source_url, source, duration_secs, genre, raw_path, status,
                   artist_id, track_id, duration_str, upload_date,
                   likes, reposts, comments, plays, thumbnail, metadata_partial,
                   tags, release_year, origin_url, origin_duration_secs
               )
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(source_url) DO UPDATE SET
                   origin_url=COALESCE(origin_url, excluded.origin_url),
                   origin_duration_secs=COALESCE(origin_duration_secs,
                                                 excluded.origin_duration_secs),
                   title=excluded.title,
                   artist=excluded.artist,
                   source=CASE WHEN excluded.source != '' THEN excluded.source ELSE source END,
                   duration_secs=excluded.duration_secs,
                   genre=CASE WHEN excluded.genre != '' THEN excluded.genre ELSE genre END,
                   raw_path=CASE WHEN excluded.raw_path != '' THEN excluded.raw_path ELSE raw_path END,
                   status=excluded.status,
                   -- Descriptive metadata is only ever IMPROVED by a re-upsert.
                   -- A sparse row (a flat playlist seed, a legacy crate payload, a
                   -- mix re-ingest) carries '' / 0 for all of this, and an
                   -- unguarded assignment would blank a row a metadata backfill had
                   -- just repaired. Same shape as tags/release_year below.
                   artist_id=CASE WHEN excluded.artist_id != '' THEN excluded.artist_id ELSE artist_id END,
                   track_id=CASE WHEN excluded.track_id != '' THEN excluded.track_id ELSE track_id END,
                   duration_str=excluded.duration_str,
                   upload_date=CASE WHEN excluded.upload_date != '' THEN excluded.upload_date ELSE upload_date END,
                   likes=CASE WHEN excluded.likes > 0 THEN excluded.likes ELSE likes END,
                   reposts=CASE WHEN excluded.reposts > 0 THEN excluded.reposts ELSE reposts END,
                   comments=CASE WHEN excluded.comments > 0 THEN excluded.comments ELSE comments END,
                   plays=CASE WHEN excluded.plays > 0 THEN excluded.plays ELSE plays END,
                   thumbnail=CASE WHEN excluded.thumbnail != '' THEN excluded.thumbnail ELSE thumbnail END,
                   metadata_partial=MIN(metadata_partial, excluded.metadata_partial),
                   tags=CASE WHEN excluded.tags != '' THEN excluded.tags ELSE tags END,
                   release_year=CASE WHEN excluded.release_year > 0
                                     THEN excluded.release_year ELSE release_year END,
                   updated_at=datetime('now')""",
            (
                title,
                artist,
                source_url,
                source,
                duration_secs,
                genre,
                raw_path,
                status,
                artist_id,
                track_id,
                duration_str,
                upload_date,
                likes,
                reposts,
                comments,
                plays,
                thumbnail,
                int(bool(metadata_partial)),
                tags,
                int(release_year or 0),
                origin_url,
                origin_duration_secs,
            ),
        )
        row = conn.execute("SELECT id FROM songs WHERE source_url=?",
                           (source_url,)).fetchone()
        song_id = row["id"] if row else cur.lastrowid
        if own:
            conn.commit()
        return song_id
    finally:
        if own:
            conn.close()


def set_quick_state(song_id: int, state: Optional[str],
                    db_path: Path = DB_PATH) -> None:
    """Record the quick tier's outcome ('done' | 'failed'), or clear it (None)
    so the pipeline runs it again for new audio."""
    conn = get_conn(db_path)
    try:
        conn.execute(
            "UPDATE songs SET quick_state=?, quick_at="
            "CASE WHEN ? IS NULL THEN NULL ELSE datetime('now') END WHERE id=?",
            (state, state, song_id))
        conn.commit()
    finally:
        conn.close()


def update_song_status(song_id: int, status: str, raw_path: str = "",
                       db_path: Path = DB_PATH):
    # A non-error status means the track advanced (or was retried) — clear any
    # stale failure reason so the UI stops showing it. Error statuses are set via
    # update_song_error(), which records the reason.
    clear_error = not str(status).startswith("error")
    conn = get_conn(db_path)
    if raw_path:
        conn.execute(
            "UPDATE songs SET status=?, raw_path=?, updated_at=datetime('now')"
            + (", last_error=NULL" if clear_error else "") + " WHERE id=?",
            (status, raw_path, song_id)
        )
    else:
        conn.execute(
            "UPDATE songs SET status=?, updated_at=datetime('now')"
            + (", last_error=NULL" if clear_error else "") + " WHERE id=?",
            (status, song_id)
        )
    conn.commit()
    conn.close()


def update_song_error(song_id: int, status: str, message: str = "",
                      db_path: Path = DB_PATH):
    """Mark a track failed at a stage and record why, so the Library can show
    the reason and offer a one-click Retry (survives a server restart, unlike
    the in-memory job registry)."""
    conn = get_conn(db_path)
    conn.execute(
        "UPDATE songs SET status=?, last_error=?, updated_at=datetime('now') WHERE id=?",
        (status, (message or "")[:500], song_id),
    )
    conn.commit()
    conn.close()


def update_song_duration(song_id: int, duration_secs: float,
                         db_path: Path = DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """UPDATE songs SET duration_secs=?, duration_str=?,
               updated_at=datetime('now') WHERE id=?""",
        (duration_secs, format_duration(duration_secs), song_id),
    )
    conn.commit()
    conn.close()


def upsert_stem(song_id: int, stem_type: str, file_path: str,
                separator: Optional[str] = None,
                db_path: Path = DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """INSERT INTO stems (song_id, stem_type, file_path, separator)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(song_id, stem_type) DO UPDATE SET
               file_path=excluded.file_path,
               separator=COALESCE(excluded.separator, separator)""",
        (song_id, stem_type, file_path, separator)
    )
    conn.commit()
    conn.close()


def resolve_audio_path(song_id: int, stem_type: str,
                       db_path: Path = DB_PATH) -> Optional[Path]:
    """Where this song's `stem_type` audio actually lives on disk, or None.

    One definition, because two of them disagreed. The audio route looked here
    AND fell back to `songs.raw_path` for 'full'; the hook renderer only ever
    read the `stems` table, so a library imported before the pipeline started
    writing a 'full' stems row played fine from the library and 404'd on the
    track screen. A missing row and a missing FILE are the same answer — the
    path is only returned if something is there to read.
    """
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT file_path FROM stems WHERE song_id=? AND stem_type=?",
            (song_id, stem_type),
        ).fetchone()
        if row and row["file_path"]:
            p = Path(row["file_path"])
            if p.exists():
                return p

        # 'full' is the downloaded mix rather than a separated stem, so it has a
        # home outside the stems table. The other types do not.
        if stem_type == "full":
            song = conn.execute(
                "SELECT raw_path FROM songs WHERE id=?", (song_id,)
            ).fetchone()
            if song and song["raw_path"]:
                p = Path(song["raw_path"])
                if p.exists():
                    return p
        return None
    finally:
        conn.close()


def update_stem_quality(song_id: int, stem_type: str, metrics: Dict,
                        db_path: Path = DB_PATH) -> None:
    """Store separation-quality metrics on an existing stems row (Phase D).

    Deliberately not part of upsert_stem: quality is measured in the analysis
    stage, long after the file is written, and upsert_stem would need a path it
    does not have."""
    conn = get_conn(db_path)
    conn.execute(
        """UPDATE stems SET quality=?, bleed=?, hf_loss=?, noise_floor=?
           WHERE song_id=? AND stem_type=?""",
        (metrics.get("quality"), metrics.get("bleed"), metrics.get("hf_loss"),
         metrics.get("noise_floor"), song_id, stem_type))
    conn.commit()
    conn.close()


def mark_pairs_input(conn: sqlite3.Connection, song_id: int) -> None:
    """Note that a scoring input of this track changed, on the caller's
    connection and inside its transaction. The dock's freshness check compares
    it with the start of the last scoring run."""
    conn.execute("UPDATE songs SET pairs_input_at=datetime('now') WHERE id=?",
                 (song_id,))


def mark_scored(song_id: int, db_path: Path = DB_PATH) -> None:
    """Note that this track's pairs are current for its inputs.

    Its own connection, because the scorer's caller has none open. Deliberately
    NOT a write of app_prefs.last_score: a per-track run never stands in for
    Score library (readme §7), so the dock's freshness check — which compares
    pairs_input_at with that pref — must not see this at all."""
    conn = get_conn(db_path)
    try:
        conn.execute("UPDATE songs SET scored_at=datetime('now') WHERE id=?",
                     (song_id,))
        conn.commit()
    finally:
        conn.close()


def needs_scoring(song_id: int, db_path: Path = DB_PATH) -> bool:
    """True when a scoring input changed since this track was last scored.

    Never scored is True. A track with no pairs_input_at at all — features
    written before the column existed — is True until it is scored once and
    then left alone: a full Score library run is what covers it, not every
    pipeline pass. Both timestamps are SQLite `datetime('now')` text, so the
    comparison has one-second resolution; api.workers.pipeline_worker's
    `_wants_scoring` carries the one case that matters."""
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT scored_at, pairs_input_at FROM songs WHERE id=?",
            (song_id,)).fetchone()
    finally:
        conn.close()
    if not row or not row["scored_at"]:
        return True
    return bool(row["pairs_input_at"] and row["pairs_input_at"] > row["scored_at"])


def _apply_corrections(conn: sqlite3.Connection, song_id: int, stem_type: str,
                       beat_times=None) -> None:
    """Put the values set by hand back over a features row the analyser has just
    written, on the caller's connection (readme §7). A bar 1 is a moment in the
    song, so it is found again on the new beats rather than by its old index."""
    for c in conn.execute(
            "SELECT * FROM feature_corrections WHERE song_id=? AND stem_type IN ('', ?)",
            (song_id, stem_type)).fetchall():
        new = {k: c[k] for k in ("bpm", "key", "mode", "beat_phase") if c[k] is not None}
        if c["key"] and c["mode"]:
            new["camelot"] = camelot_for(c["key"], c["mode"])
        beats = list(beat_times) if beat_times is not None else []
        if c["beat_phase"] is not None and c["bar_one_sec"] is not None and beats:
            new["beat_phase"] = min(range(len(beats)),
                                    key=lambda i: abs(beats[i] - c["bar_one_sec"])) % 4
        if new:
            conn.execute(
                f"UPDATE features SET {', '.join(f'{k}=?' for k in new)} "
                "WHERE song_id=? AND stem_type=?", (*new.values(), song_id, stem_type))


def _save_correction(conn: sqlite3.Connection, song_id: int, stem_type: str,
                     values: Dict) -> None:
    """Remember what the user set by hand; fields not given keep what they had."""
    conn.execute("INSERT OR IGNORE INTO feature_corrections (song_id, stem_type) VALUES (?, ?)",
                 (song_id, stem_type))
    conn.execute(
        f"UPDATE feature_corrections SET {', '.join(f'{k}=?' for k in values)}, "
        "updated_at=datetime('now') WHERE song_id=? AND stem_type=?",
        (*values.values(), song_id, stem_type))


def hand_bpm_by_song(song_ids, db_path: Path = DB_PATH) -> Dict[int, float]:
    """{song_id: the BPM the user typed}, for the songs that have one."""
    want = {int(s) for s in song_ids}
    conn = get_conn(db_path)
    try:
        return {r["song_id"]: float(r["bpm"]) for r in conn.execute(
            "SELECT song_id, bpm FROM feature_corrections "
            "WHERE stem_type='' AND bpm IS NOT NULL") if r["song_id"] in want}
    finally:
        conn.close()


def set_beat_phase(song_id: int, stem_type: str, phase: int,
                   db_path: Path = DB_PATH) -> int:
    """Declare which beat of the bar a stem's grid starts on, and remember it
    across re-analysis. Returns the rows updated (0 = not analysed yet)."""
    conn = get_conn(db_path)
    try:
        updated = conn.execute(
            "UPDATE features SET beat_phase=? WHERE song_id=? AND stem_type=?",
            (phase, song_id, stem_type)).rowcount
        if updated:
            beats = arrays.get(conn, song_id, stem_type, "beat_times")
            _save_correction(conn, song_id, stem_type, {
                "beat_phase": phase,
                "bar_one_sec": beats[phase] if phase < len(beats) else None})
            mark_pairs_input(conn, song_id)
        conn.commit()
        return updated
    finally:
        conn.close()


def upsert_features(song_id: int, stem_type: str, features: dict,
                    db_path: Path = DB_PATH):
    mfcc = features.pop("mfcc", None)
    mfcc_json = json.dumps(mfcc) if mfcc is not None else None
    # The big arrays go to the BLOB store on this same connection, in this
    # same transaction (database/arrays.py); None clears a stale one, as the
    # NULL column used to.
    array_values = {k: features.pop(k, None) for k in _FEATURES_ARRAY_KEYS}
    band_energy = features.pop("band_energy", None)
    band_energy_json = json.dumps(band_energy) if band_energy is not None else None
    conn = get_conn(db_path)
    try:
        conn.execute(
            """INSERT INTO features
                   (song_id, stem_type, bpm, bpm_confidence, key, mode, camelot,
                    key_confidence, beat_phase, loudness_rms, energy, mfcc_json,
                    spectral_centroid, spectral_rolloff, zero_crossing_rate,
                    band_energy_json, residual_vocal_ratio,
                    hook_start, hook_end, hook_role)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(song_id, stem_type) DO UPDATE SET
                   bpm=excluded.bpm, bpm_confidence=excluded.bpm_confidence,
                   key=excluded.key, mode=excluded.mode, camelot=excluded.camelot,
                   key_confidence=excluded.key_confidence,
                   beat_phase=excluded.beat_phase,
                   loudness_rms=excluded.loudness_rms, energy=excluded.energy,
                   mfcc_json=excluded.mfcc_json,
                   spectral_centroid=excluded.spectral_centroid,
                   spectral_rolloff=excluded.spectral_rolloff,
                   zero_crossing_rate=excluded.zero_crossing_rate,
                   band_energy_json=excluded.band_energy_json,
                   residual_vocal_ratio=excluded.residual_vocal_ratio,
                   hook_start=excluded.hook_start, hook_end=excluded.hook_end,
                   hook_role=excluded.hook_role""",
            (song_id, stem_type,
             features.get("bpm"), features.get("bpm_confidence"),
             features.get("key"), features.get("mode"), features.get("camelot"),
             features.get("key_confidence"), features.get("beat_phase") or 0,
             features.get("loudness_rms"), features.get("energy"), mfcc_json,
             features.get("spectral_centroid"), features.get("spectral_rolloff"),
             features.get("zero_crossing_rate"),
             band_energy_json, features.get("residual_vocal_ratio"),
             features.get("hook_start"), features.get("hook_end"),
             features.get("hook_role"))
        )
        for name, values in array_values.items():
            arrays.put(conn, song_id, stem_type, name, values)
        _apply_corrections(conn, song_id, stem_type, array_values.get("beat_times"))
        mark_pairs_input(conn, song_id)
        conn.commit()
    finally:
        conn.close()


def update_features_extras(song_id: int, stem_type: str, extras: Dict,
                           db_path: Path = DB_PATH) -> int:
    """Write the analyser name and the Essentia-only columns of one features
    row (analysis/project.EXTRA_COLUMNS). Separate from upsert_features for the
    same reason update_hook is: that statement owns the core columns, and these
    are filled by a different analyser on a different schedule."""
    from analysis.project import EXTRA_COLUMNS
    cols = [c for c in EXTRA_COLUMNS if c in extras]
    if not cols:
        return 0
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            f"UPDATE features SET {', '.join(f'{c}=?' for c in cols)} "
            "WHERE song_id=? AND stem_type=?",
            [extras[c] for c in cols] + [song_id, stem_type])
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def update_hook(song_id: int, stem_type: str, hook: Optional[Dict],
                db_path: Path = DB_PATH) -> int:
    """Write just the hook window for one stem.

    Deliberately NOT upsert_features: that statement overwrites every column
    from the row it is given, so calling it with only hook fields would blank
    out bpm, key and the rest. Hooks are computed after sections exist, one
    stage later than the features they sit beside.
    """
    if not hook:
        return 0
    conn = get_conn(db_path)
    cur = conn.execute(
        """UPDATE features SET hook_start=?, hook_end=?, hook_role=?
           WHERE song_id=? AND stem_type=?""",
        (hook.get("hook_start"), hook.get("hook_end"), hook.get("hook_role"),
         song_id, stem_type),
    )
    conn.commit()
    updated = cur.rowcount
    conn.close()
    return updated


def get_song(song_id: int, db_path: Path = DB_PATH) -> Optional[Dict]:
    conn = get_conn(db_path)
    row = conn.execute("SELECT * FROM songs WHERE id=?", (song_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_song_by_url(source_url: str, db_path: Path = DB_PATH,
                    conn: Optional[sqlite3.Connection] = None) -> Optional[Dict]:
    """Look up a song by its exact source_url (used for pre-ingest dedup).
    Callers should pass an already-normalized URL (ingest.sources.normalize_url)
    so trivial variants of the same link collide.

    The import link counts too: a track whose audio came from a YouTube
    substitute is still the SoundCloud link you pasted, and pasting it again
    must not import it twice.

    `conn` reads on the caller's connection — and so sees its uncommitted
    rows — and leaves it open."""
    if not source_url:
        return None
    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM songs WHERE source_url=? OR origin_url=? "
            "ORDER BY source_url=? DESC LIMIT 1",
            (source_url, source_url, source_url)).fetchone()
    finally:
        if own:
            conn.close()
    return dict(row) if row else None


def get_song_by_track_id(track_id: str, db_path: Path = DB_PATH) -> Optional[Dict]:
    """Look up a song by its SoundCloud numeric track id.

    A secondary key, not a primary one: track_id is '' for rows ingested through
    the mixes path and for anything upserted before the column existed, so a miss
    here means "unknown", never "not in the library". Check source_url first."""
    if not track_id:
        return None
    conn = get_conn(db_path)
    row = conn.execute("SELECT * FROM songs WHERE track_id=?", (str(track_id),)).fetchone()
    conn.close()
    return dict(row) if row else None


def songs_by_identity(source_urls: Sequence[str] = (),
                      track_ids: Sequence[str] = (),
                      db_path: Path = DB_PATH,
                      conn: Optional[sqlite3.Connection] = None) -> Dict[str, Dict[str, Dict]]:
    """Which of these SoundCloud tracks are already in the library.

    One query for a whole page of Discovery results — the alternative is a round
    trip per row. Returns ``{"by_url": {url: row}, "by_track_id": {tid: row}}``
    holding only the light fields a result row needs to render a badge.

    Empty track ids are dropped before the query: '' is the default for rows that
    never learned their id, so matching on it would claim every such row is the
    track being looked at.

    `conn` reads on the caller's connection (so a batch sees its own
    uncommitted rows) and leaves it open."""
    urls = [u for u in {str(u) for u in source_urls} if u]
    tids = [t for t in {str(t) for t in track_ids} if t]
    out: Dict[str, Dict[str, Dict]] = {"by_url": {}, "by_track_id": {}}
    if not urls and not tids:
        return out

    clauses, params = [], []
    if urls:
        # The import link as well as the audio's: see get_song_by_url.
        marks = ",".join("?" * len(urls))
        clauses.append(f"source_url IN ({marks}) OR origin_url IN ({marks})")
        params.extend(urls + urls)
    if tids:
        clauses.append(f"(track_id != '' AND track_id IN ({','.join('?' * len(tids))}))")
        params.extend(tids)

    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, artist, source_url, origin_url, track_id, status, last_error "
            f"FROM songs WHERE {' OR '.join(clauses)}", params).fetchall()
    finally:
        if own:
            conn.close()

    url_set, tid_set = set(urls), set(tids)
    for row in rows:
        r = dict(row)
        for url in (r["origin_url"], r["source_url"]):
            if url and url in url_set:
                out["by_url"][url] = r
        if r["track_id"] and r["track_id"] in tid_set:
            out["by_track_id"][r["track_id"]] = r
    return out


def crate_membership(source_urls: Sequence[str] = (),
                     track_ids: Sequence[str] = (),
                     db_path: Path = DB_PATH) -> Dict[str, List[Dict]]:
    """Which crates already hold these SoundCloud tracks.

    The crate-badge counterpart to ``songs_by_identity``, and deliberately the
    same contract: one query for a whole page of Discovery results rather than a
    round trip per row. Returns
    ``{"by_url": {url: [crate, ...]}, "by_track_id": {tid: [crate, ...]}}`` where
    a crate is ``{"crate_id", "name", "item_id"}``. A row in no crate is simply
    absent, so the caller can treat a missing key as "none".

    ``item_id`` is the handle ``remove_crate_items`` takes. Nothing reads it yet;
    it is carried so a per-row remove does not need a reshaped response.

    Lists are ordered by crate name so chips do not reshuffle between renders.

    Callers pass URLs already normalised — in this codebase the route normalises
    and the model does not, matching ``add_crate_items``.

    Empty track ids are dropped before the query, for the reason
    ``songs_by_identity`` documents: '' is the default for a row that never
    learned its id, so matching on it would claim every such row is a member."""
    urls = [u for u in {str(u) for u in source_urls} if u]
    tids = [t for t in {str(t) for t in track_ids} if t]
    out: Dict[str, Dict[str, List[Dict]]] = {"by_url": {}, "by_track_id": {}}
    if not urls and not tids:
        return out

    clauses, params = [], []
    if urls:
        clauses.append(f"i.source_url IN ({','.join('?' * len(urls))})")
        params.extend(urls)
    if tids:
        clauses.append(
            f"(i.track_id != '' AND i.track_id IN ({','.join('?' * len(tids))}))")
        params.extend(tids)

    conn = get_conn(db_path)
    rows = conn.execute(
        "SELECT i.id AS item_id, i.source_url, i.track_id, "
        "       c.id AS crate_id, c.name AS name "
        "FROM crate_items i JOIN crates c ON c.id = i.crate_id "
        f"WHERE {' OR '.join(clauses)} "
        "ORDER BY c.name COLLATE NOCASE, c.id", params).fetchall()
    conn.close()

    url_set, tid_set = set(urls), set(tids)
    for row in rows:
        r = dict(row)
        crate = {"crate_id": r["crate_id"], "name": r["name"], "item_id": r["item_id"]}
        if r["source_url"] in url_set:
            out["by_url"].setdefault(r["source_url"], []).append(crate)
        if r["track_id"] and r["track_id"] in tid_set:
            out["by_track_id"].setdefault(r["track_id"], []).append(dict(crate))
    return out


def delete_song(song_id: int, db_path: Path = DB_PATH) -> Dict:
    """Delete a song and every derived row (features, sections, stems, mashup
    candidates), and drop the back-reference from any mix_tracks. Returns
    ``{"existed": bool, "files": [paths]}`` — the on-disk audio/stem files the
    caller must unlink (this function only touches the database). There is no FK
    cascade, so children are removed explicitly."""
    conn = get_conn(db_path)
    song = conn.execute("SELECT id, raw_path FROM songs WHERE id=?", (song_id,)).fetchone()
    if not song:
        conn.close()
        return {"existed": False, "files": []}
    files: List[str] = []
    if song["raw_path"]:
        files.append(song["raw_path"])
    for r in conn.execute("SELECT file_path FROM stems WHERE song_id=?", (song_id,)).fetchall():
        if r["file_path"]:
            files.append(r["file_path"])
    conn.execute("DELETE FROM features WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM feature_corrections WHERE song_id=?", (song_id,))
    arrays.delete_for(conn, song_id)
    conn.execute("DELETE FROM sections WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM stems WHERE song_id=?", (song_id,))
    conn.execute(
        "DELETE FROM mashup_candidates WHERE vocal_song_id=? OR inst_song_id=?",
        (song_id, song_id))
    # Keep the tracklist rows but drop the link so the mix can be re-ingested.
    conn.execute("UPDATE mix_tracks SET song_id=NULL WHERE song_id=?", (song_id,))
    # Same for crates: the shortlist entry survives a deleted download (that is
    # the point of a crate), but it must stop claiming to be a library group's
    # member or the group's count outruns the rows it can filter to.
    conn.execute("UPDATE crate_items SET song_id=NULL WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM embeddings WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM song_bars WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM songs WHERE id=?", (song_id,))
    conn.commit()
    conn.close()
    return {"existed": True, "files": files}


def set_audio_provenance(song_id: int, provenance: Optional[Dict],
                         db_path: Path = DB_PATH) -> None:
    """Record where this song's audio file came from (None clears it). The
    shape: {via: soundcloud|youtube|youtube_fallback|manual, url, title,
    uploader, score, duration_secs, expected_secs}."""
    conn = get_conn(db_path)
    conn.execute("UPDATE songs SET audio_provenance=? WHERE id=?",
                 (json.dumps(provenance) if provenance else None, song_id))
    conn.commit()
    conn.close()


def set_song_origin(song_id: int, origin_url: str,
                    origin_duration_secs: Optional[float] = None,
                    artist: Optional[str] = None,
                    db_path: Path = DB_PATH) -> None:
    """Restore the link a track was imported from, re-fetched after a download
    fallback overwrote it. The only writer of origin_* besides the insert: this
    is recovery of what was always true, not a change of what was asked for.

    A re-fetched length replaces a stored one (a preview's never does), and a
    credited artist replaces an uploader handle only when one is given."""
    dur = (float(origin_duration_secs)
           if origin_duration_secs and float(origin_duration_secs) > _PREVIEW_MAX_SECS
           else None)
    conn = get_conn(db_path)
    conn.execute(
        """UPDATE songs SET origin_url=?,
               origin_duration_secs=COALESCE(?, origin_duration_secs),
               artist=COALESCE(NULLIF(?, ''), artist),
               updated_at=datetime('now')
           WHERE id=?""",
        (origin_url, dur, artist or "", song_id))
    conn.commit()
    conn.close()


# The descriptive columns a metadata re-fetch may restore, split by how a blank
# is read. A re-fetch that comes back with no genre means "this upload has no
# genre" — plenty do — not "throw away the genre we hold", so a blank never
# overwrites (readme §5: unknown is not bad, and never zero).
_METADATA_TEXT_FIELDS = ("genre", "tags", "upload_date", "thumbnail",
                         "track_id", "artist_id")
_METADATA_COUNT_FIELDS = ("plays", "likes", "reposts", "comments", "release_year")


def update_song_metadata(song_id: int, row: Dict,
                         db_path: Path = DB_PATH) -> Dict:
    """Write a canonical ingest row's descriptive metadata onto an existing song
    and clear ``metadata_partial``.

    This exists because a backfill CANNOT go through ``upsert_song``: its
    ON CONFLICT sets ``status=excluded.status`` (default 'queued'), which would
    rewind every analysed track it touched back through download → Demucs →
    analysis. Only descriptive columns are written here. status, source_url,
    source, raw_path, duration_secs, origin_url, origin_duration_secs and
    last_error belong to the pipeline and the download fallback, and are left
    exactly as they are.

    ``title`` and ``artist`` are filled only when what is stored is blank or
    'Unknown'. A mix tracklist's credited artist beats a SoundCloud uploader
    handle, which is precisely the trap §5.1's artist rule is about.

    Returns ``{"fields": [...]}`` — the columns this call actually changed.
    """
    sets: List[str] = []
    params: List = []
    changed: List[str] = []

    for key in _METADATA_TEXT_FIELDS:
        value = row.get(key)
        if value in (None, ""):
            continue
        sets.append(f"{key}=?")
        params.append(str(value))
        changed.append(key)

    for key in _METADATA_COUNT_FIELDS:
        try:
            value = int(row.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if value <= 0:
            continue
        sets.append(f"{key}=?")
        params.append(value)
        changed.append(key)

    for key in ("title", "artist"):
        value = str(row.get(key) or "").strip()
        if not value or value == "Unknown":
            continue
        sets.append(f"{key}=CASE WHEN COALESCE(NULLIF({key}, ''), 'Unknown')='Unknown'"
                    f" THEN ? ELSE {key} END")
        params.append(value)
        changed.append(f"{key}?")   # ? = only if it was blank

    # Unconditional, even when the fetch carried nothing new: the row HAS been
    # re-fetched, so it is no longer a flat-only seed waiting for one. Leaving
    # the flag up would queue it for the same backfill forever.
    sets.append("metadata_partial=0")
    sets.append("updated_at=datetime('now')")
    params.append(song_id)

    conn = get_conn(db_path)
    try:
        conn.execute(f"UPDATE songs SET {', '.join(sets)} WHERE id=?", params)
        conn.commit()
    finally:
        conn.close()
    return {"fields": changed}


def partial_metadata_song_ids(db_path: Optional[Path] = None) -> List[int]:
    """Songs seeded from flat/sparse ingest data whose full metadata fetch never
    landed: genre, year, play counts and the SoundCloud track id are all still
    blank, while the audio and analysis are fine. What the 'metadata' bulk
    action re-fetches."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        return [r[0] for r in conn.execute(
            "SELECT id FROM songs WHERE metadata_partial=1 ORDER BY id")]
    finally:
        conn.close()


def confirm_audio(song_id: int, db_path: Path = DB_PATH) -> Optional[Dict]:
    """Record that you listened to this track's audio and it IS the record.

    Added to what the provenance already says (a fallback's upload title,
    uploader, score) rather than replacing it, and pinned to the current
    source_url: audio later downloaded from a different link is different audio,
    so stages._record_provenance drops the confirmation then. Returns the new
    provenance, or None when the song is missing or has no downloaded audio."""
    from ingest.sources import classify_url
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT source_url, raw_path, audio_provenance FROM songs WHERE id=?",
            (song_id,)).fetchone()
        if not row or not row["raw_path"]:
            return None
        try:
            prov = json.loads(row["audio_provenance"] or "null") or {}
        except (TypeError, ValueError):
            prov = {}
        if prov.get("url") != row["source_url"]:
            prov = {"via": classify_url(row["source_url"])[0], "url": row["source_url"]}
        prov["confirmed"] = True
        conn.execute("UPDATE songs SET audio_provenance=? WHERE id=?",
                     (json.dumps(prov), song_id))
        conn.commit()
        return prov
    finally:
        conn.close()


def update_song_url(song_id: int, new_url: str, db_path: Path = DB_PATH,
                    provenance: Optional[Dict] = None) -> Dict:
    """Point a song at a new source_url and reset its derived pipeline data so a
    re-run re-downloads from the new URL. Deletes stale stems/features/sections
    rows + mashup candidates, blanks raw_path, and sets status back to 'queued'.
    Returns ``{"files": [paths]}`` of stale audio/stem files for the caller to
    unlink. Raises ValueError on an empty URL, a missing song, or a collision
    with another song's URL (source_url is UNIQUE).

    ``provenance`` replaces songs.audio_provenance (None clears it — the next
    download writes its own). origin_url is never touched."""
    new_url = (new_url or "").strip()
    if not new_url:
        raise ValueError("URL cannot be empty")
    conn = get_conn(db_path)
    song = conn.execute("SELECT id, raw_path FROM songs WHERE id=?", (song_id,)).fetchone()
    if not song:
        conn.close()
        raise ValueError("song not found")
    clash = conn.execute(
        "SELECT id FROM songs WHERE source_url=? AND id != ?", (new_url, song_id)).fetchone()
    if clash:
        conn.close()
        raise ValueError(f"Another track (id {clash['id']}) already uses that URL")
    files: List[str] = []
    if song["raw_path"]:
        files.append(song["raw_path"])
    for r in conn.execute("SELECT file_path FROM stems WHERE song_id=?", (song_id,)).fetchall():
        if r["file_path"]:
            files.append(r["file_path"])
    conn.execute("DELETE FROM features WHERE song_id=?", (song_id,))
    # A tempo, key or bar 1 set by hand described the recording being replaced.
    conn.execute("DELETE FROM feature_corrections WHERE song_id=?", (song_id,))
    arrays.delete_for(conn, song_id)
    conn.execute("DELETE FROM sections WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM stems WHERE song_id=?", (song_id,))
    conn.execute(
        "DELETE FROM mashup_candidates WHERE vocal_song_id=? OR inst_song_id=?",
        (song_id, song_id))
    # Different audio: the judgements stay (irreplaceable), but the section
    # indexes they name belonged to the old file's structure.
    conn.execute(
        """UPDATE pair_feedback SET sections_stale=1
           WHERE (vocal_song_id=? AND vocal_section IS NOT NULL)
              OR (inst_song_id=? AND inst_section IS NOT NULL)""",
        (song_id, song_id))
    conn.execute(
        """UPDATE studio_ratings SET sections_stale=1
           WHERE (vocal_song_id=? AND vocal_section IS NOT NULL)
              OR (inst_song_id=? AND inst_section IS NOT NULL)""",
        (song_id, song_id))
    # source follows the link: a track pointed back at SoundCloud must stop
    # claiming the YouTube source a fallback once gave it.
    from ingest.sources import classify_url
    source = classify_url(new_url)[0]
    conn.execute(
        "UPDATE songs SET source_url=?, source=?, raw_path='', status='queued', "
        "last_error=NULL, audio_provenance=?, updated_at=datetime('now') WHERE id=?",
        (new_url, source if source != "unknown" else "",
         json.dumps(provenance) if provenance else None, song_id))
    conn.commit()
    conn.close()
    return {"files": files}


def get_all_songs(db_path: Path = DB_PATH) -> List[Dict]:
    conn = get_conn(db_path)
    rows = conn.execute("SELECT * FROM songs ORDER BY id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_songs_by_status(*statuses: str, db_path: Path = DB_PATH) -> List[Dict]:
    """Return songs whose status is in the given set, in id order.
    Pass no statuses to get every song."""
    conn = get_conn(db_path)
    if not statuses:
        rows = conn.execute("SELECT * FROM songs ORDER BY id").fetchall()
    else:
        placeholders = ",".join("?" * len(statuses))
        rows = conn.execute(
            f"SELECT * FROM songs WHERE status IN ({placeholders}) ORDER BY id",
            statuses,
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]




def get_features_for_song(song_id: int, stem_type: str = "full",
                           db_path: Path = DB_PATH) -> Optional[Dict]:
    """One stem's features row, decoded, with its beat grid and waveform
    envelope put back from `feature_arrays` (absent = unmeasured, so the key is
    left out rather than set to an empty list)."""
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM features WHERE song_id=? AND stem_type=?",
            (song_id, stem_type)
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        for name in _FEATURES_ARRAY_KEYS:
            got = arrays.get(conn, song_id, stem_type, name)
            if got:
                d[name] = got
    finally:
        conn.close()
    if d.get("mfcc_json"):
        d["mfcc"] = json.loads(d.pop("mfcc_json"))
    else:
        d.pop("mfcc_json", None)
    if d.get("band_energy_json"):
        d["band_energy"] = json.loads(d.pop("band_energy_json"))
    else:
        d.pop("band_energy_json", None)
    return d


_FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
                  "Cb": "B", "Fb": "E"}

# Camelot wheel — mirrors analysis.analyze.{KEY_NAMES,CAMELOT}, duplicated here so
# manual corrections don't drag in numpy/librosa via the analysis module.
_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_CAMELOT = {
    (0,  "major"): "8B",  (1,  "major"): "3B",  (2,  "major"): "10B",
    (3,  "major"): "5B",  (4,  "major"): "12B", (5,  "major"): "7B",
    (6,  "major"): "2B",  (7,  "major"): "9B",  (8,  "major"): "4B",
    (9,  "major"): "11B", (10, "major"): "6B",  (11, "major"): "1B",
    (0,  "minor"): "5A",  (1,  "minor"): "12A", (2,  "minor"): "7A",
    (3,  "minor"): "2A",  (4,  "minor"): "9A",  (5,  "minor"): "4A",
    (6,  "minor"): "11A", (7,  "minor"): "6A",  (8,  "minor"): "1A",
    (9,  "minor"): "8A",  (10, "minor"): "3A",  (11, "minor"): "10A",
}


def camelot_for(key: Optional[str], mode: Optional[str]) -> Optional[str]:
    """Map a musical key + mode (e.g. 'A', 'minor') to its Camelot wheel code
    (e.g. '8A'). Returns None for an unrecognised key/mode. Flats are normalised
    to the sharp spelling used by the analyser."""
    if not key or not mode:
        return None
    k = _FLAT_TO_SHARP.get(key, key)
    if k not in _KEY_NAMES or mode not in ("major", "minor"):
        return None
    return _CAMELOT.get((_KEY_NAMES.index(k), mode))


def update_features_manual(song_id: int, *, bpm: Optional[float] = None,
                           key: Optional[str] = None, mode: Optional[str] = None,
                           db_path: Path = DB_PATH) -> int:
    """Apply a producer's manual correction to a song's analysed features.

    The correction is applied to every stem row (full/vocals/instrumental) for
    the song, because a song's tempo and key are shared across its stems and the
    matcher reads BPM/key from the vocals and instrumental rows. Camelot is
    recomputed whenever key or mode changes. Only the fields passed are touched.
    What differs from the full mix's stored value is remembered in
    `feature_corrections` and put back after every later analysis: the editor
    sends every field, and one left alone is not a correction.
    Returns the number of feature rows updated (0 = track not analysed yet)."""
    conn = get_conn(db_path)
    rows = conn.execute(
        "SELECT stem_type, bpm, key, mode FROM features WHERE song_id=?", (song_id,)
    ).fetchall()
    was = next((r for r in rows if r["stem_type"] == "full"), None)
    updated = 0
    for r in rows:
        new_key = key if key is not None else r["key"]
        new_mode = mode if mode is not None else r["mode"]
        sets: list[str] = []
        params: list = []
        if bpm is not None:
            sets.append("bpm=?"); params.append(float(bpm))
        if key is not None:
            sets.append("key=?"); params.append(key)
        if mode is not None:
            sets.append("mode=?"); params.append(mode)
        if key is not None or mode is not None:
            sets.append("camelot=?"); params.append(camelot_for(new_key, new_mode))
        if not sets:
            break
        params += [song_id, r["stem_type"]]
        conn.execute(
            f"UPDATE features SET {', '.join(sets)} WHERE song_id=? AND stem_type=?",
            params,
        )
        updated += 1
    if updated:
        was = was or rows[0]
        by_hand: Dict = {}
        if bpm is not None and (was["bpm"] is None or float(bpm) != was["bpm"]):
            by_hand["bpm"] = float(bpm)
        new = (key if key is not None else was["key"],
               mode if mode is not None else was["mode"])
        if new != (was["key"], was["mode"]):
            by_hand.update(key=new[0], mode=new[1])
        if by_hand:
            _save_correction(conn, song_id, "", by_hand)
        mark_pairs_input(conn, song_id)
    conn.commit()
    conn.close()
    return updated


def get_stem_facts(song_ids, db_path: Path = DB_PATH) -> Dict:
    """What a pair's recipe needs about each side, for a page of songs in one
    query: {(song_id, stem_type): {lufs, true_peak, quality, bleed, bpm,
    bpm_candidates_json, tags_json, genre}} for the full mix and the two-stem
    view (tags and genre feed matcher/compat.pair_compat). Missing rows
    are simply absent — the recipe reads absence as unmeasured."""
    ids = sorted({int(i) for i in song_ids if i is not None})
    if not ids:
        return {}
    conn = get_conn(db_path)
    try:
        marks = ",".join("?" * len(ids))
        rows = conn.execute(
            f"""SELECT f.song_id, f.stem_type, f.lufs, f.true_peak, f.bpm,
                       f.bpm_candidates_json, st.quality, st.bleed,
                       f.tags_json,
                       (SELECT genre FROM songs WHERE id = f.song_id) AS genre
                FROM features f
                LEFT JOIN stems st ON st.song_id=f.song_id AND st.stem_type=f.stem_type
                WHERE f.song_id IN ({marks})
                  AND f.stem_type IN ('full', 'vocals', 'instrumental')""",
            ids).fetchall()
    finally:
        conn.close()
    return {(r["song_id"], r["stem_type"]): dict(r) for r in rows}


def get_all_features(stem_type: str = "full",
                     columns: Optional[Sequence[str]] = None,
                     song_ids: Optional[Sequence[int]] = None,
                     db_path: Path = DB_PATH,
                     conn: Optional[sqlite3.Connection] = None) -> List[Dict]:
    """Every row for one stem type, joined with the song's title, artist and
    variant cluster and the stem's quality.

    `columns` restricts the `features` projection — pass FEATURES_SCORING_COLUMNS
    on the scoring and dedup paths. None selects every column of `features`,
    which no longer includes the big arrays (they are in `feature_arrays`; ask
    for them by name through database/arrays.py).

    `song_ids` limits it to those songs, which is what makes
    `dedup.assign_variant_cluster` one track's worth of work rather than the
    library's.

    `conn` reuses the caller's connection (and leaves it open).
    """
    own = conn is None
    conn = conn or get_conn(db_path)
    try:
        proj = "f.*" if not columns else ", ".join(f"f.[{c}]" for c in columns)
        where = ["f.stem_type = ?"]
        args: list = [stem_type]
        if song_ids is not None:
            ids = [int(i) for i in song_ids]
            if not ids:
                return []
            where.append(f"f.song_id IN ({','.join('?' * len(ids))})")
            args += ids
        rows = conn.execute(
            f"""SELECT {proj}, s.title, s.artist, s.variant_cluster,
                       st.quality AS stem_quality
                  FROM features f
                  JOIN songs s ON s.id = f.song_id
                  LEFT JOIN stems st ON st.song_id = f.song_id
                                    AND st.stem_type = f.stem_type
                 WHERE {' AND '.join(where)}""", args).fetchall()
    finally:
        if own:
            conn.close()
    result = []
    for r in rows:
        d = dict(r)
        if d.get("mfcc_json"):
            d["mfcc"] = json.loads(d.pop("mfcc_json"))
        if d.get("band_energy_json"):
            d["band_energy"] = json.loads(d.pop("band_energy_json"))
        result.append(d)
    return result

# ── Sections (song structure: intro/verse/chorus/drop/…) ─────────────────────

# A judged section is carried to the new section it overlaps most, when that
# overlap covers MORE than this much of the OLD section. At or below it the
# music the verdict was about is no longer one section (an exact half-split has
# two equal claims), and moving it would be a guess.
SECTION_REMAP_MIN_OVERLAP = 0.5


def section_index_map(old: List[Dict], new: List[Dict],
                      min_overlap: float = SECTION_REMAP_MIN_OVERLAP) -> Dict[int, Optional[int]]:
    """old section_index -> new section_index (or None when unmappable), by the
    largest time overlap, measured as a fraction of the old section, which must
    exceed ``min_overlap``."""
    out: Dict[int, Optional[int]] = {}
    for o in old:
        o0, o1 = float(o["start_sec"]), float(o["end_sec"])
        length = max(o1 - o0, 1e-9)
        best, best_frac = None, 0.0
        for n in new:
            ov = min(o1, float(n["end_sec"])) - max(o0, float(n["start_sec"]))
            frac = ov / length
            if frac > best_frac:
                best, best_frac = int(n["section_index"]), frac
        out[int(o["section_index"])] = best if best_frac > min_overlap else None
    return out


# Section indexes are one namespace per segmentation engine: the Essentia cut
# numbers its sections from 0, allin1's (database/alignment.py) from this base.
# pair_feedback, pair_notes and mashup_candidates all key a pair on
# its section indexes, so disjoint ranges keep a judgement of an Essentia
# "chorus over drop" from ever naming an allin1 section, with no key change to
# any of those tables.
ALLIN1_SECTION_BASE = 1000
# The same for a section's row id where the Segments screen uses it as the
# segment's id: sections_allin1 rows are numbered from here, so a segment id
# names one table's row without asking which.
ALLIN1_SEGMENT_ID_BASE = 100_000_000


def section_namespace(index: Optional[int]) -> str:
    return "allin1" if index is not None and int(index) >= ALLIN1_SECTION_BASE \
        else "essentia"


def remap_feedback_sections(conn: sqlite3.Connection, song_id: int,
                            old: List[Dict], new: List[Dict],
                            namespace: str = "essentia") -> Dict[str, int]:
    """Carry every pair_feedback row that names one of this song's sections onto
    the re-cut structure, inside the caller's transaction.

    ``pair_feedback`` is irreplaceable (readme §7): nothing here deletes a row.
    A row whose section maps cleanly is re-pointed and cleared of
    ``sections_stale``; a row with any side that does not map keeps its
    indexes and is flagged ``sections_stale = 1``. If carrying the mappable
    rows would make two rows share one key (two old sections collapsing into
    one new one), nothing is moved and every affected row is flagged instead.
    Raises RuntimeError on a row-count change, which the caller's rollback
    turns into "nothing happened".

    Only the sides whose index is in ``namespace`` (section_namespace) are
    this structure's: the other engine's indexes are left exactly as they are.
    """
    old_by_idx = {int(o["section_index"]): o for o in old}
    new_by_idx = {int(n["section_index"]): n for n in new}
    identical = (set(old_by_idx) == set(new_by_idx) and all(
        abs(float(old_by_idx[i]["start_sec"]) - float(new_by_idx[i]["start_sec"])) < 1e-6
        and abs(float(old_by_idx[i]["end_sec"]) - float(new_by_idx[i]["end_sec"])) < 1e-6
        for i in old_by_idx))
    if identical:
        return {"moved": 0, "flagged": 0, "kept": 0}
    mapping = section_index_map(old, new)
    _remap_studio_ratings(conn, song_id, mapping, namespace)

    rows = conn.execute(
        """SELECT id, vocal_song_id, inst_song_id, vocal_section, inst_section,
                  COALESCE(sections_stale, 0) AS sections_stale
             FROM pair_feedback WHERE vocal_song_id=? OR inst_song_id=?""",
        (song_id, song_id)).fetchall()
    if not rows:
        return {"moved": 0, "flagged": 0, "kept": 0}
    before = conn.execute("SELECT COUNT(*) FROM pair_feedback").fetchone()[0]

    plan = []            # (id, new_vocal_section, new_inst_section, stale)
    for r in rows:
        if r["sections_stale"]:
            # Its indexes name an OLDER structure than the one being replaced:
            # mapping them through this one would move a guess.
            plan.append((r["id"], r["vocal_section"], r["inst_section"], 1))
            continue
        vs, is_ = r["vocal_section"], r["inst_section"]
        ok = True
        if (r["vocal_song_id"] == song_id and vs is not None
                and section_namespace(vs) == namespace):
            vs = mapping.get(int(vs))
            ok = ok and vs is not None
        if (r["inst_song_id"] == song_id and is_ is not None
                and section_namespace(is_) == namespace):
            is_ = mapping.get(int(is_))
            ok = ok and is_ is not None
        if ok:
            plan.append((r["id"], vs, is_, 0))
        else:
            plan.append((r["id"], r["vocal_section"], r["inst_section"], 1))

    keys = {}
    by_id = {r["id"]: r for r in rows}
    collision = False
    for rid, vs, is_, _stale in plan:
        r = by_id[rid]
        key = (r["vocal_song_id"], r["inst_song_id"],
               -1 if vs is None else vs, -1 if is_ is None else is_)
        if key in keys:
            collision = True
            break
        keys[key] = rid
    if collision:
        plan = [(r["id"], r["vocal_section"], r["inst_section"], 1) for r in rows]

    # Two passes, so a swap (1->2, 2->1) never meets itself on the unique index:
    # park every moving row on an index no section can have, then land it.
    moving = [p for p in plan if (p[1], p[2]) != (by_id[p[0]]["vocal_section"],
                                                  by_id[p[0]]["inst_section"])]
    for rid, _vs, _is, _st in moving:
        conn.execute("UPDATE pair_feedback SET vocal_section=-1000000-id, "
                     "inst_section=-1000000-id WHERE id=?", (rid,))
    for rid, vs, is_, stale in plan:
        conn.execute("UPDATE pair_feedback SET vocal_section=?, inst_section=?, "
                     "sections_stale=? WHERE id=?", (vs, is_, stale, rid))

    after = conn.execute("SELECT COUNT(*) FROM pair_feedback").fetchone()[0]
    if after != before:
        raise RuntimeError(f"pair_feedback remap changed the row count {before}->{after}")
    flagged = sum(1 for p in plan if p[3])
    return {"moved": len(moving) if not collision else 0, "flagged": flagged,
            "kept": len(plan) - flagged - (len(moving) if not collision else 0)}


def _remap_studio_ratings(conn: sqlite3.Connection, song_id: int,
                          mapping: Dict[int, int], namespace: str) -> None:
    """remap_feedback_sections' rule for the settings saved with a rating.
    Append-only, so there is no key two rows could collide on: each row moves
    with its sections or is flagged."""
    for r in conn.execute(
            "SELECT id, vocal_song_id, inst_song_id, vocal_section, inst_section "
            "FROM studio_ratings WHERE sections_stale=0 AND (vocal_song_id=? OR inst_song_id=?)",
            (song_id, song_id)).fetchall():
        new, ok = {}, True
        for song, col in (("vocal_song_id", "vocal_section"), ("inst_song_id", "inst_section")):
            idx = r[col]
            if r[song] == song_id and idx is not None and section_namespace(idx) == namespace:
                idx = mapping.get(int(idx))
                ok = ok and idx is not None
            new[col] = idx
        if ok:
            conn.execute("UPDATE studio_ratings SET vocal_section=?, inst_section=? WHERE id=?",
                         (new["vocal_section"], new["inst_section"], r["id"]))
        else:
            conn.execute("UPDATE studio_ratings SET sections_stale=1 WHERE id=?", (r["id"],))


# The columns a section row is written with, after (song_id, section_index),
# and their values in that order. Shared by replace_sections and the allin1
# sections table (database/alignment.py), so the two engines' rows can never
# disagree about how a measurement is stored.
SECTION_INSERT_COLUMNS = (
    "start_sec", "end_sec", "label", "energy", "vocal_presence", "repetition",
    "confidence", "chroma_json", "bass_chroma_json", "chroma_vocal_json",
    "chroma_bed_json", "key", "mode", "camelot", "key_confidence",
    "bpm", "bpm_source", "bpm_confidence",
    "energy_absolute", "energy_slope", "energy_trend",
    "beat_times_json", "downbeats_json", "beat_count", "bar_count",
    "beats_per_bar", "phrase_length_bars", "section_class", "provisional",
    "vocal_activity", "band_energy_vocal_json", "band_energy_bed_json", "f0_json",
)


def section_values(s: Dict) -> tuple:
    def _j(key):
        return json.dumps(s[key]) if s.get(key) else None
    return (
        float(s["start_sec"]), float(s["end_sec"]), s.get("label", ""),
        s.get("energy"), s.get("vocal_presence"),
        int(s.get("repetition", 1)), s.get("confidence"),
        _j("chroma"), _j("bass_chroma"), _j("chroma_vocal"), _j("chroma_bed"),
        s.get("key"), s.get("mode"), s.get("camelot"), s.get("key_confidence"),
        s.get("bpm"), s.get("bpm_source"), s.get("bpm_confidence"),
        s.get("energy_absolute"), s.get("energy_slope"), s.get("energy_trend"),
        _j("beat_times"), _j("downbeats"),
        s.get("beat_count"), s.get("bar_count"),
        s.get("beats_per_bar"), s.get("phrase_length_bars"),
        s.get("section_class"), 1 if s.get("provisional") else 0,
        s.get("vocal_activity"),
        _j("band_energy_vocal"), _j("band_energy_bed"), _j("f0"),
    )


def replace_sections(song_id: int, sections: List[Dict],
                     db_path: Path = DB_PATH) -> None:
    """Replace all structure sections for a song with a fresh analysis result,
    carrying the user's judgements of the old sections onto the new ones
    (remap_feedback_sections) in the same transaction.

    Each section dict: start_sec, end_sec, label, energy, vocal_presence,
    repetition, confidence."""
    conn = get_conn(db_path)
    old = [dict(r) for r in conn.execute(
        "SELECT section_index, start_sec, end_sec FROM sections WHERE song_id=?",
        (song_id,)).fetchall()]
    conn.execute("DELETE FROM sections WHERE song_id=?", (song_id,))
    conn.executemany(
        f"INSERT INTO sections (song_id, section_index, {', '.join(SECTION_INSERT_COLUMNS)}) "
        f"VALUES (?,?,{','.join('?' * len(SECTION_INSERT_COLUMNS))})",
        [(song_id, idx, *section_values(s)) for idx, s in enumerate(sections)],
    )
    new = [{"section_index": idx, "start_sec": float(s["start_sec"]),
            "end_sec": float(s["end_sec"])} for idx, s in enumerate(sections)]
    try:
        outcome = remap_feedback_sections(conn, song_id, old, new)
    except Exception:
        # Sections and judgements move together or not at all.
        conn.rollback()
        conn.close()
        raise
    mark_pairs_input(conn, song_id)
    conn.commit()
    conn.close()
    if outcome.get("moved") or outcome.get("flagged"):
        import logging
        logging.getLogger(__name__).info(
            "song %s: re-cut sections carried %d judgement(s), flagged %d",
            song_id, outcome["moved"], outcome["flagged"])


def relabel_sections(db_path: Path = DB_PATH) -> int:
    """Re-run the section labeller (analysis/structure.label_segments) over the
    stored measurements of every track — energy, vocal presence, repetition —
    and write the labels that changed. Returns how many tracks changed.

    The one writer of `sections` besides replace_sections, and only of
    `label`/`confidence`: boundaries and indexes never move, so judgements in
    pair_feedback still name the same music and need no remap. It lets a
    labeller fix reach an analysed library without re-analysing it; Score
    library runs it first (api/workers/match_worker.py)."""
    from analysis.structure import label_segments
    conn = get_conn(db_path)
    changed = 0
    try:
        rows = conn.execute(
            "SELECT song_id, section_index, label, confidence, energy, vocal_presence, "
            "repetition FROM sections ORDER BY song_id, section_index").fetchall()
        by_song: Dict[int, list] = {}
        for r in rows:
            by_song.setdefault(r["song_id"], []).append(dict(r))
        for song_id, secs in by_song.items():
            has_vocals = any(s["vocal_presence"] is not None for s in secs)
            fresh = label_segments([{"energy": s["energy"],
                                     "vocal_presence": s["vocal_presence"],
                                     "repetition": s["repetition"]} for s in secs],
                                   has_vocals=has_vocals)
            diff = [(f["label"], f["confidence"], song_id, s["section_index"])
                    for s, f in zip(secs, fresh) if f["label"] != s["label"]]
            if not diff:
                continue
            conn.executemany("UPDATE sections SET label=?, confidence=? "
                             "WHERE song_id=? AND section_index=?", diff)
            mark_pairs_input(conn, song_id)
            changed += 1
        conn.commit()
    finally:
        conn.close()
    return changed


def _engine(engine: Optional[str]) -> str:
    if engine:
        return engine
    from config import current_segmentation_engine
    return current_segmentation_engine()


def get_sections(song_id: int, db_path: Path = DB_PATH,
                 engine: Optional[str] = None) -> List[Dict]:
    """A song's sections under the segmentation engine (the configured one when
    not named). In allin1 mode a track allin1 has not cut — or could not —
    keeps its Essentia sections: the per-track fallback (readme §5.5)."""
    if _engine(engine) == "allin1":
        from database.alignment import get_allin1_sections
        a1 = get_allin1_sections(song_id, db_path=db_path)
        if a1:
            return a1
    conn = get_conn(db_path)
    rows = conn.execute(
        "SELECT * FROM sections WHERE song_id=? ORDER BY section_index",
        (song_id,),
    ).fetchall()
    conn.close()
    return [_decode_section(r) for r in rows]


_SECTION_JSON_COLUMNS = (("chroma_json", "chroma"),
                         ("bass_chroma_json", "bass_chroma"),
                         ("chroma_vocal_json", "chroma_vocal"),
                         ("chroma_bed_json", "chroma_bed"),
                         ("beat_times_json", "beat_times"),
                         ("downbeats_json", "downbeats"),
                         ("band_energy_vocal_json", "band_energy_vocal"),
                         ("band_energy_bed_json", "band_energy_bed"),
                         ("f0_json", "f0"))


def _decode_section(row) -> Dict:
    """A sections row with its JSON columns decoded the same way features
    does, so callers never see a JSON string where a vector is expected."""
    d = dict(row)
    for src, dest in _SECTION_JSON_COLUMNS:
        if d.get(src):
            d[dest] = json.loads(d.pop(src))
        else:
            d.pop(src, None)
    return d


def sections_for_songs(song_ids, db_path: Path = DB_PATH,
                       engine: Optional[str] = None) -> Dict[int, List[Dict]]:
    """get_sections for many songs in one query: {song_id: [section, ...]}."""
    if _engine(engine) == "allin1":
        from database.alignment import allin1_sections_for_songs
        out = sections_for_songs(song_ids, db_path, engine="essentia")
        out.update(allin1_sections_for_songs(out.keys(), db_path=db_path))
        return out
    ids = sorted({int(i) for i in song_ids if i is not None})
    out: Dict[int, List[Dict]] = {i: [] for i in ids}
    if not ids:
        return out
    conn = get_conn(db_path)
    try:
        for start in range(0, len(ids), 900):     # SQLite's variable limit
            chunk = ids[start:start + 900]
            rows = conn.execute(
                f"SELECT * FROM sections WHERE song_id IN ({','.join('?' * len(chunk))}) "
                "ORDER BY song_id, section_index", chunk).fetchall()
            for r in rows:
                out[r["song_id"]].append(_decode_section(r))
    finally:
        conn.close()
    return out


def upsert_candidate(vocal: dict, inst: dict, scores: dict,
                     combo_type: str = "vocal_over_instrumental",
                     scorer: str = "heuristic", model_version: Optional[str] = None,
                     db_path: Path = DB_PATH):
    """
    Insert or update a mashup_candidates row for a vocal+instrumental pair.
    combo_type: 'vocal_over_instrumental' | 'instrumental_over_instrumental'
    scorer:     'heuristic' | 'model'  (which scorer produced score_total)

    One pair, one commit. Library-wide scoring uses bulk_upsert_candidates.
    """
    conn = get_conn(db_path)
    conn.execute(_CANDIDATE_INSERT_SQL,
                 candidate_row(vocal, inst, scores, combo_type,
                               scorer, model_version))
    conn.commit()
    conn.close()


_CANDIDATE_INSERT_SQL = """INSERT INTO mashup_candidates (
       combo_type,
       vocal_song_id, vocal_title, vocal_artist,
       vocal_bpm, vocal_key, vocal_camelot,
       inst_song_id, inst_title, inst_artist,
       inst_bpm, inst_key, inst_camelot,
       inst_energy,
       score_total, score_bpm, score_key, score_energy, score_timbre,
       score_collision, scorer, model_version,
       vocal_section_idx, inst_section_idx,
       vocal_section_start, vocal_section_end,
       inst_section_start, inst_section_end, score_section,
       vocal_section_label, inst_section_label,
       section_bars_vocal, section_bars_bed,
       section_loop_repeats, section_note,
       score_phrase, score_rhythm, score_structure,
       score_label, score_duration, score_voice,
       score_room_section, score_coverage, score_energy_match,
       alignment_downbeat, alignment_offset, target_bpm,
       tempo_adjustment, pitch_adjustment,
       score_slot, slot_occupancy, slot_phrase_match, slot_register,
       slot_phrase_err_ms,
       window_bars, vocal_window_bar, bed_window_bar, score_window,
       window_vocal_start, window_vocal_onset, window_vocal_end,
       score_original, original_notes, original_balance, original_level,
       original_shift, original_confidence,
       score_effort, effort_stretch, effort_pitch,
       effort_tempo_fold, effort_grid, effort_key_certainty, effort_downbeat,
       harmonic_shift, harmonic_confidence, bass_clash,
       score_timing, timing_ok, timing_err_mean_ms, timing_err_max_ms,
       vocal_phrase_start, vocal_pickup_ms, bed_landing_sec,
       engine, engine_version, pipeline,
       dropin_mask, camelot_shift,
       score_rule, model_prob
   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
             ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
             ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
             ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
   ON CONFLICT(combo_type, vocal_song_id, inst_song_id,
               COALESCE(vocal_section_idx, -1), COALESCE(inst_section_idx, -1))
   DO UPDATE SET
       score_total=excluded.score_total,
       score_rule=excluded.score_rule,
       model_prob=excluded.model_prob,
       vocal_section_idx=excluded.vocal_section_idx,
       inst_section_idx=excluded.inst_section_idx,
       vocal_section_start=excluded.vocal_section_start,
       vocal_section_end=excluded.vocal_section_end,
       inst_section_start=excluded.inst_section_start,
       inst_section_end=excluded.inst_section_end,
       score_section=excluded.score_section,
       vocal_section_label=excluded.vocal_section_label,
       inst_section_label=excluded.inst_section_label,
       section_bars_vocal=excluded.section_bars_vocal,
       section_bars_bed=excluded.section_bars_bed,
       section_loop_repeats=excluded.section_loop_repeats,
       section_note=excluded.section_note,
       score_phrase=excluded.score_phrase,
       score_rhythm=excluded.score_rhythm,
       score_structure=excluded.score_structure,
       score_label=excluded.score_label,
       score_duration=excluded.score_duration,
       score_voice=excluded.score_voice,
       score_room_section=excluded.score_room_section,
       score_coverage=excluded.score_coverage,
       score_energy_match=excluded.score_energy_match,
       alignment_downbeat=excluded.alignment_downbeat,
       alignment_offset=excluded.alignment_offset,
       target_bpm=excluded.target_bpm,
       tempo_adjustment=excluded.tempo_adjustment,
       pitch_adjustment=excluded.pitch_adjustment,
       score_slot=excluded.score_slot,
       slot_occupancy=excluded.slot_occupancy,
       slot_phrase_match=excluded.slot_phrase_match,
       slot_register=excluded.slot_register,
       slot_phrase_err_ms=excluded.slot_phrase_err_ms,
       window_bars=excluded.window_bars,
       vocal_window_bar=excluded.vocal_window_bar,
       bed_window_bar=excluded.bed_window_bar,
       score_window=excluded.score_window,
       window_vocal_start=excluded.window_vocal_start,
       window_vocal_onset=excluded.window_vocal_onset,
       window_vocal_end=excluded.window_vocal_end,
       score_original=excluded.score_original,
       original_notes=excluded.original_notes,
       original_balance=excluded.original_balance,
       original_level=excluded.original_level,
       original_shift=excluded.original_shift,
       original_confidence=excluded.original_confidence,
       dropin_mask=excluded.dropin_mask,
       camelot_shift=excluded.camelot_shift,
       score_effort=excluded.score_effort,
       effort_stretch=excluded.effort_stretch,
       effort_pitch=excluded.effort_pitch,
       effort_tempo_fold=excluded.effort_tempo_fold,
       effort_grid=excluded.effort_grid,
       effort_key_certainty=excluded.effort_key_certainty,
       effort_downbeat=excluded.effort_downbeat,
       harmonic_shift=excluded.harmonic_shift,
       harmonic_confidence=excluded.harmonic_confidence,
       bass_clash=excluded.bass_clash,
       score_timing=excluded.score_timing,
       timing_ok=excluded.timing_ok,
       timing_err_mean_ms=excluded.timing_err_mean_ms,
       timing_err_max_ms=excluded.timing_err_max_ms,
       vocal_phrase_start=excluded.vocal_phrase_start,
       vocal_pickup_ms=excluded.vocal_pickup_ms,
       bed_landing_sec=excluded.bed_landing_sec,
       engine=excluded.engine,
       engine_version=excluded.engine_version,
       pipeline=excluded.pipeline,
       score_bpm=excluded.score_bpm,
       score_key=excluded.score_key,
       score_energy=excluded.score_energy,
       score_timbre=excluded.score_timbre,
       scorer=excluded.scorer,
       model_version=excluded.model_version,
       vocal_bpm=excluded.vocal_bpm,
       vocal_key=excluded.vocal_key,
       vocal_camelot=excluded.vocal_camelot,
       inst_bpm=excluded.inst_bpm,
       inst_key=excluded.inst_key,
       inst_camelot=excluded.inst_camelot,
       inst_energy=excluded.inst_energy"""


# Bind order for the section-pair block. MUST match the column list and the
# placeholder count in _CANDIDATE_INSERT_SQL — candidate_row splats this, so
# adding a name here without adding it there shifts every later binding.
SECTION_PAIR_COLUMNS = (
    "vocal_section_idx", "inst_section_idx",
    "vocal_section_start", "vocal_section_end",
    "inst_section_start", "inst_section_end", "score_section",
    "vocal_section_label", "inst_section_label",
    "section_bars_vocal", "section_bars_bed",
    "section_loop_repeats", "section_note",
    "score_phrase", "score_rhythm", "score_structure",
    "score_label", "score_duration", "score_voice",
    "score_room_section", "score_coverage", "score_energy_match",
    "alignment_downbeat", "alignment_offset", "target_bpm",
    "tempo_adjustment", "pitch_adjustment",
    # The vacated slot (readme §5.7): how well the vocal replaces the bed's
    # own, and the best 8/16-bar phrase window inside the pairing.
    "score_slot", "slot_occupancy", "slot_phrase_match", "slot_register",
    "slot_phrase_err_ms",
    "window_bars", "vocal_window_bar", "bed_window_bar", "score_window",
    # Where the window plays (phrase_align.play_spans), in the vocal's seconds.
    "window_vocal_start", "window_vocal_onset", "window_vocal_end",
    # The bed against the vocal's own original, bar by bar (matcher/original.py).
    "score_original", "original_notes", "original_balance", "original_level",
    "original_shift", "original_confidence",
)

# What matcher/original.terms gives a placed pairing, as stored.
ORIGINAL_COLUMNS = ("score_original", "original_notes", "original_balance",
                    "original_level", "original_shift", "original_confidence")

# The part of SECTION_PAIR_COLUMNS only a PLACED pairing has (the allin1
# engine's section search): the slot and the phrase window.
SLOT_COLUMNS = ("score_slot", "slot_occupancy", "slot_phrase_match",
                "slot_register", "slot_phrase_err_ms",
                "window_bars", "vocal_window_bar", "bed_window_bar", "score_window",
                "window_vocal_start", "window_vocal_onset", "window_vocal_end")

# What the Drop-in rule reads that is a fact of the two SONGS, stored at
# scoring time so the rule can run in SQL (matcher/compat.dropin_mask): which
# key relations hold as they stand and after a one-semitone move of the bed,
# whether the tempi are within the Drop-in window, and the Camelot transpose
# (recipe.bed_shift's fallback).
DROPIN_COLUMNS = ("dropin_mask", "camelot_shift")


# Phrase placement and provenance (allin1 engine, readme §5.7). From the section
# pair when it carries them (matcher/phrase_align.place, top_section_pairs),
# else from the scores — so a section-less row still records its engine.
TIMING_COLUMNS = (
    "score_timing", "timing_ok", "timing_err_mean_ms", "timing_err_max_ms",
    "vocal_phrase_start", "vocal_pickup_ms", "bed_landing_sec",
    "engine", "engine_version", "pipeline",
)


# The column each candidate_row value binds to, read off the insert itself so
# the two cannot drift.
CANDIDATE_COLUMNS = tuple(
    c.strip() for c in
    _CANDIDATE_INSERT_SQL.split("(", 1)[1].split(")", 1)[0].split(",")
    if c.strip())


def candidate_dict(vocal: dict, inst: dict, scores: dict,
                   combo_type: str = "vocal_over_instrumental",
                   scorer: str = "heuristic",
                   model_version: Optional[str] = None,
                   section_pair: Optional[dict] = None) -> Dict:
    """candidate_row as the dict a stored row reads back as — for a pair
    scored live (matcher/segment_match.py) rather than read from the table."""
    return dict(zip(CANDIDATE_COLUMNS, candidate_row(
        vocal, inst, scores, combo_type, scorer, model_version, section_pair)))


def candidate_row(vocal: dict, inst: dict, scores: dict,
                  combo_type: str = "vocal_over_instrumental",
                  scorer: str = "heuristic",
                  model_version: Optional[str] = None,
                  section_pair: Optional[dict] = None) -> tuple:
    """The parameter tuple for one mashup_candidates row.

    Split out so the bulk writer and upsert_candidate bind the same columns in
    the same order — a scoring run inserts hundreds of thousands of these, and
    two copies of a 33-placeholder tuple would drift.

    `section_pair` is matcher.sections.best_section_pair's result, or None when
    either side has no usable structure yet (the columns then stay NULL and
    readers fall back to the track's hook)."""
    sp = section_pair or {}
    return (
        combo_type,
        vocal["song_id"], vocal.get("title"), vocal.get("artist"),
        vocal.get("bpm"), vocal.get("key"), vocal.get("camelot"),
        inst["song_id"], inst.get("title"), inst.get("artist"),
        inst.get("bpm"), inst.get("key"), inst.get("camelot"),
        inst.get("energy"),
        scores["total"], scores["bpm_score"], scores["key_score"],
        scores["energy_score"], scores["timbre_score"],
        scores.get("collision_score"), scorer, model_version,
        *(sp.get(col) for col in SECTION_PAIR_COLUMNS),
        *(scores.get(col) for col in EFFORT_COLUMNS),
        *(scores.get(col) for col in HARMONY_COLUMNS),
        *(sp.get(col) if sp.get(col) is not None else scores.get(col)
          for col in TIMING_COLUMNS),
        *(scores.get(col) for col in DROPIN_COLUMNS),
        # The rule's own total (a model's blend, if any, is applied after the
        # run selects its rows — matcher/learning.blend_table) and the model's
        # probability, which only that pass writes.
        scores.get("rule_total", scores["total"]), scores.get("model_prob"),
    )


def bulk_upsert_candidates(rows, db_path: Path = DB_PATH,
                           chunk_size: int = 5000) -> int:
    """Write many candidate rows (from candidate_row) in one transaction.

    upsert_candidate opens a connection, commits and closes per pair — fine for
    a one-off, ruinous for a library-wide re-score where every commit is an
    fsync. Scoring ~900 songs produces on the order of 100k rows; batching them
    into executemany chunks inside a single transaction turns hours of disk
    sync into seconds. Returns the number of rows written."""
    rows = list(rows)
    if not rows:
        return 0
    conn = get_conn(db_path)
    try:
        for start in range(0, len(rows), chunk_size):
            conn.executemany(_CANDIDATE_INSERT_SQL, rows[start:start + chunk_size])
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def delete_song_candidates(song_ids, keep_scorers=(), db_path: Path = DB_PATH) -> int:
    """Remove the vocal-over-instrumental rows with any of `song_ids` on
    either side — the rows a per-track scoring run is about to rewrite.
    Rows whose scorer is in `keep_scorers` (a forced pair) stay."""
    ids = [int(x) for x in song_ids]
    if not ids:
        return 0
    marks = ",".join("?" * len(ids))
    keep = list(keep_scorers)
    keep_sql = f" AND COALESCE(scorer, '') NOT IN ({','.join('?' * len(keep))})" if keep else ""
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            f"""DELETE FROM mashup_candidates
                WHERE combo_type='vocal_over_instrumental'
                  AND (vocal_song_id IN ({marks}) OR inst_song_id IN ({marks})){keep_sql}""",
            (*ids, *ids, *keep))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def clear_candidates(db_path: Path = DB_PATH) -> None:
    """Wipe all scored pairs so a re-score reflects exactly the current features
    and pre-filter thresholds (no stale pairs left over from a looser run).

    Note this does NOT touch pair_feedback: the user's judgments are training
    data, not derived output, and must outlive any number of re-scores."""
    conn = get_conn(db_path)
    conn.execute("DELETE FROM mashup_candidates")
    conn.commit()
    conn.close()


# The spec (§13) names four states: good | bad | saved | ignored. The repo has
# had three verdicts plus two suppression tables since T2.1, and that shape is
# BETTER than the spec's, because it separates "I judged this" from "stop
# showing me this" — conflating them poisons the training set with rows the user
# hid for reasons that have nothing to do with whether the mashup works.
#
# So the vocabulary is mapped, not migrated. The learned scorer trains on these
# values today and a rename would invalidate every stored judgement:
#
#     spec 'good'    -> 'ok'            spec 'saved'   -> 'love'
#     spec 'bad'     -> 'no'            spec 'ignored' -> pair_hidden / track_excluded
VERDICTS = ("love", "ok", "no")

# Stars and verdicts are two views of one judgement, and the mapping is total in
# both directions so neither column can be the only truth. The scorer trains on
# `verdict`; the UI collects `rating`. A star always writes both; a row judged
# before stars existed still reads back as one.
RATING_TO_VERDICT = {5: "love", 4: "love", 3: "ok", 2: "no", 1: "no"}
VERDICT_TO_RATING = {"love": 5, "ok": 3, "no": 1}


def verdict_for_rating(rating: Optional[int]) -> Optional[str]:
    """The verdict a star implies, or None when there is no star."""
    return RATING_TO_VERDICT.get(int(rating)) if rating is not None else None


def rating_for_verdict(verdict: Optional[str]) -> Optional[int]:
    """The star a verdict implies. Used to fill NULL `rating` on legacy rows —
    4 and 2 are unreachable this way, which is correct: they were never said."""
    return VERDICT_TO_RATING.get(verdict) if verdict else None


def upsert_pair_feedback(vocal_song_id: int, inst_song_id: int,
                         verdict: Optional[str] = None,
                         vocal_section: Optional[int] = None,
                         inst_section: Optional[int] = None,
                         features: Optional[Dict] = None,
                         rating: Optional[int] = None,
                         mix: Optional[Dict] = None,
                         db_path: Path = DB_PATH) -> None:
    """Record (or correct) the user's verdict on one SECTION PAIR.

    Keyed on the sections as well as the songs: "chorus over drop" and "verse
    over breakdown" are different judgements about the same two records, and
    before P2.0 the second silently overwrote the first.

    `features` is the feature snapshot the judged candidate was generated from.
    Stored because score_all_pairs truncates mashup_candidates on every run, so
    a verdict is otherwise only as reproducible as the last re-score.

    Pass a `rating` (1-5), a `verdict`, or both. A rating alone derives its
    verdict, so the learned scorer keeps seeing the signal it trains on without
    knowing stars exist. A verdict alone leaves `rating` NULL rather than
    inventing a star the user never picked; readers fill it in.

    `mix` is the Studio arrangement a star was given to (clean_studio_mix). It
    is appended to studio_ratings in the same transaction; training
    reads what was changed in it (matcher/corrections.py, readme §5.14)."""
    if rating is not None:
        rating = int(rating)
        if not 1 <= rating <= 5:
            raise ValueError(f"rating must be 1-5, got {rating}")
    if verdict is None:
        verdict = verdict_for_rating(rating)
    if verdict not in VERDICTS:
        raise ValueError("a verdict or a rating is required")
    conn = get_conn(db_path)
    engine, pipeline, snapshot = _judged_provenance(
        conn, vocal_song_id, inst_song_id, vocal_section, inst_section)
    if features is None:
        features = snapshot
    conn.execute(
        """INSERT INTO pair_feedback
               (vocal_song_id, inst_song_id, vocal_section, inst_section,
                verdict, rating, features_json, engine, pipeline)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(vocal_song_id, inst_song_id,
                       COALESCE(vocal_section, -1), COALESCE(inst_section, -1))
           DO UPDATE SET
               verdict=excluded.verdict,
               engine=COALESCE(excluded.engine, pair_feedback.engine),
               pipeline=COALESCE(excluded.pipeline, pair_feedback.pipeline),
               -- Same rule as features_json: a correction that carries no star
               -- (the ✓/~/✗ path in Discover) must not wipe one already given.
               rating=COALESCE(excluded.rating, pair_feedback.rating),
               -- Keep the original snapshot when the correction carries none,
               -- rather than blanking what the first judgement recorded.
               features_json=COALESCE(excluded.features_json, pair_feedback.features_json),
               created_at=datetime('now')""",
        (vocal_song_id, inst_song_id, vocal_section, inst_section, verdict,
         rating, json.dumps(features, ensure_ascii=False) if features else None,
         engine, pipeline),
    )
    if mix is not None and rating is not None:
        conn.execute(
            """INSERT INTO studio_ratings(vocal_song_id, inst_song_id, vocal_section,
                                          inst_section, rating, mix_json, engine)
               VALUES (?,?,?,?,?,?,?)""",
            (vocal_song_id, inst_song_id, vocal_section, inst_section, rating,
             json.dumps(mix, ensure_ascii=False), engine))
    conn.commit()
    conn.close()


# A lane's settings as Studio saves them, suggested and final alike. Stored and
# learned from later, so like the verdicts a name is added, never changed.
STUDIO_LANE_SETTINGS = (
    "rate", "semitones", "offset_sec", "start_sec", "end_sec", "gain",
    "eq_low", "eq_mid", "eq_high", "duck_db", "hp_hz", "lp_hz", "fade_in", "fade_out")
STUDIO_TIMING = ("vocal_sec", "bed_sec_suggested", "bed_sec", "shift_sec", "shift_beats")
STUDIO_MIX_MAX_LANES = 16


def clean_studio_mix(mix) -> Optional[Dict]:
    """The arrangement a rating was given to, as studio_ratings stores it, or
    None when it is not one. Known fields only, numbers finite or None: an
    unmeasured suggestion is NULL, never 0 (readme §7)."""
    import math

    def num(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        return round(float(v), 5)

    def whole(v):
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def settings(d):
        return {k: num(d.get(k)) for k in STUDIO_LANE_SETTINGS} if isinstance(d, dict) else None

    if not isinstance(mix, dict) or not isinstance(mix.get("lanes"), list):
        return None
    lanes = []
    for lane in mix["lanes"][:STUDIO_MIX_MAX_LANES]:
        if not isinstance(lane, dict) or whole(lane.get("song_id")) is None \
                or not isinstance(lane.get("final"), dict):
            return None
        lanes.append({
            "role": lane.get("role") if lane.get("role") in ("vocal", "bed", "layer") else "layer",
            "song_id": lane["song_id"], "stem": str(lane.get("stem") or "")[:20],
            "bpm": num(lane.get("bpm")), "muted": bool(lane.get("muted")),
            "suggested": settings(lane.get("suggested")), "final": settings(lane["final"])})
    if not lanes:
        return None
    timing = mix.get("timing")
    armed = mix.get("suggested_sections")
    return {
        "v": 1, "project_bpm": num(mix.get("project_bpm")), "crossfade": num(mix.get("crossfade")),
        "suggested_sections": {k: whole(armed.get(k)) for k in ("vocal", "bed")}
        if isinstance(armed, dict) else None,
        "timing": {k: num(timing.get(k)) for k in STUDIO_TIMING} if isinstance(timing, dict) else None,
        "lanes": lanes}


def get_studio_ratings(db_path: Path = DB_PATH, include_cleared: bool = False) -> List[Dict]:
    """Every rating given in Studio with the settings it was given to, oldest
    first, `mix` decoded. The newest row per pairing is the one that stands;
    `cleared_at` marks those whose rating was taken back."""
    conn = get_conn(db_path)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM studio_ratings" + ("" if include_cleared else " WHERE cleared_at IS NULL")
        + " ORDER BY id").fetchall()]
    conn.close()
    for r in rows:
        r["mix"] = json.loads(r.pop("mix_json"))
    return rows


# What a judgement's snapshot keeps of the stored row it rated: the scores and
# the timing terms (readme §5.7), so ratings can later tune the timing weight
# and the engines can be compared on the pairs people actually rated.
_JUDGED_SNAPSHOT = ("score_total", "score_section", "score_timing", "timing_ok",
                    "timing_err_mean_ms", "timing_err_max_ms", "vocal_pickup_ms",
                    "alignment_offset", "harmonic_confidence", "score_effort")


def _judged_provenance(conn, vocal_song_id, inst_song_id, vocal_section, inst_section):
    """(engine, pipeline, snapshot) for the pair being judged: off the stored
    candidate row when there is one, else from the section's namespace and
    the configured engine — so every rating records which engine chose it."""
    try:
        r = conn.execute(
            f"""SELECT engine, pipeline, {', '.join(_JUDGED_SNAPSHOT)}
                  FROM mashup_candidates
                 WHERE vocal_song_id=? AND inst_song_id=?
                   AND COALESCE(vocal_section_idx, -1) = COALESCE(?, -1)
                   AND COALESCE(inst_section_idx, -1) = COALESCE(?, -1)
                 ORDER BY score_total DESC LIMIT 1""",
            (vocal_song_id, inst_song_id, vocal_section, inst_section)).fetchone()
    except sqlite3.OperationalError:
        r = None
    if r is not None and r["engine"]:
        snap = {k: r[k] for k in _JUDGED_SNAPSHOT if r[k] is not None}
        return r["engine"], r["pipeline"], (snap or None)
    engine = (section_namespace(vocal_section) if vocal_section is not None
              else _engine(None))
    return engine, None, None


# Why a pair got its star — picked on the card after rating. `good` reasons are
# offered on 3-5 stars, `bad` on 1-3. The keys are stored; the labels are the
# UI's (pairModel.VERDICT_REASONS, pinned equal by a test). Renaming a key
# orphans every stored use of it, like the verdict names (§7).
FEEDBACK_REASONS = {
    "vocal_sits": "good", "groove": "good", "energy_lift": "good",
    "contrast": "good", "harmony": "good",
    "key_clash": "bad", "timing_off": "bad", "vocal_buried": "bad",
    "bass_mud": "bad", "energy_mismatch": "bad", "bad_separation": "bad",
    "boring": "bad",
}


def set_pair_feedback_reasons(vocal_song_id: int, inst_song_id: int,
                              vocal_section: Optional[int],
                              inst_section: Optional[int],
                              reasons: Sequence[str],
                              db_path: Path = DB_PATH) -> int:
    """Attach the reasons for one judgement. Returns rows updated: 0 when the
    pair has no judgement, because a reason is about a verdict and never
    stands in for one. An empty list clears them. Unknown keys raise.

    The WHERE mirrors ux_pair_feedback_section (see delete_pair_feedback)."""
    clean = []
    for r in reasons:
        if r not in FEEDBACK_REASONS:
            raise ValueError(f"unknown reason {r!r}")
        if r not in clean:
            clean.append(r)
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            """UPDATE pair_feedback SET reasons_json = ?
                WHERE vocal_song_id = ?
                  AND inst_song_id = ?
                  AND COALESCE(vocal_section, -1) = COALESCE(?, -1)
                  AND COALESCE(inst_section, -1) = COALESCE(?, -1)""",
            (json.dumps(clean) if clean else None, vocal_song_id, inst_song_id,
             vocal_section, inst_section))
        conn.commit()
        return cur.rowcount or 0
    finally:
        conn.close()


def delete_pair_feedback(vocal_song_id: int, inst_song_id: int,
                         vocal_section: Optional[int] = None,
                         inst_section: Optional[int] = None,
                         db_path: Path = DB_PATH) -> int:
    """Forget one section pair's judgement entirely. Returns rows removed.

    This is the ONLY way to unsay a judgement, and it removes the whole row —
    the star and the verdict together — because `verdict` is NOT NULL, so there
    is no state meaning "rated nothing". That is the intent: a stray `3` from
    the dock's number keys wrote `verdict='ok'` as well, and clearing the star
    has to clear what it implied. It does mean a verdict set elsewhere (Studio's
    pills, the implicit `ok` an FL export records) goes with it.

    The WHERE clause mirrors ux_pair_feedback_section exactly, COALESCE
    included: match the index loosely and a NULL-sectioned row would survive a
    clear that appeared to succeed."""
    conn = get_conn(db_path)
    cur = conn.execute(
        """DELETE FROM pair_feedback
            WHERE vocal_song_id = ?
              AND inst_song_id = ?
              AND COALESCE(vocal_section, -1) = COALESCE(?, -1)
              AND COALESCE(inst_section, -1) = COALESCE(?, -1)""",
        (vocal_song_id, inst_song_id, vocal_section, inst_section),
    )
    # The settings saved with it stay, marked: a rating taken back teaches nothing.
    conn.execute(
        """UPDATE studio_ratings SET cleared_at = datetime('now')
            WHERE vocal_song_id = ?
              AND inst_song_id = ?
              AND COALESCE(vocal_section, -1) = COALESCE(?, -1)
              AND COALESCE(inst_section, -1) = COALESCE(?, -1)
              AND cleared_at IS NULL""",
        (vocal_song_id, inst_song_id, vocal_section, inst_section),
    )
    conn.commit()
    n = cur.rowcount or 0
    conn.close()
    return n


def get_pair_feedback(verdict: str = "", db_path: Path = DB_PATH) -> List[Dict]:
    """Every judgment, newest first. Pass a verdict to filter."""
    conn = get_conn(db_path)
    sql = "SELECT * FROM pair_feedback"
    params: list = []
    if verdict:
        sql += " WHERE verdict = ?"
        params.append(verdict)
    sql += " ORDER BY created_at DESC, id DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    out = []
    for r in rows:
        row = dict(r)
        # Rows judged before stars existed carry no rating. Deriving one here
        # rather than in the UI means every caller sees one shape.
        if row.get("rating") is None:
            row["rating"] = rating_for_verdict(row.get("verdict"))
        try:
            row["reasons"] = json.loads(row.pop("reasons_json", None) or "[]")
        except (TypeError, ValueError):
            row["reasons"] = []
        out.append(row)
    return out


def get_candidates(min_score: float = 0.0, limit: int = 100,
                   db_path: Path = DB_PATH) -> List[Dict]:
    """Return all scored mashup candidates ordered by total score descending."""
    conn = get_conn(db_path)
    rows = conn.execute(
        """SELECT * FROM mashup_candidates
           WHERE score_total >= ?
           ORDER BY score_total DESC
           LIMIT ?""",
        (min_score, limit)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# The single section term a caller may rank by, mapped to its column. The dock
# draws these same four as LBL / DUR / VOI / PHR on every card — one table, so a
# sort button and the bar it corresponds to can never drift apart.
SECTION_TERM_ORDERS = {
    "duration": "score_duration",
    "voice": "score_voice",
    "phrase": "score_phrase",
}


# Only "+" and the tracklist's own "w/": "x", "with" and "vs" live inside real
# credits and titles ("Calvin Harris x Dua Lipa", "Dancing with a Stranger").
_TWO_TRACK_RE = re.compile(r"\s*\+\s*|\s+w/\s+", re.IGNORECASE)


def _two_track_query(search: str) -> Optional[tuple[str, str]]:
    """("A", "B") for a pair search written "A + B" or "A w/ B", else None.
    Only a split that leaves two non-empty terms counts, so "Fire +" is still a
    one-song search."""
    parts = _TWO_TRACK_RE.split(search.strip(), maxsplit=1)
    if len(parts) == 2 and all(re.search(r"\w", p) for p in parts):
        return parts[0].strip(), parts[1].strip()
    return None


# ── Candidate percentiles (readme §5.7, "Listing") ───────────────────────────
#
# A pair's score_percentile and energy_pct are SQL's PERCENT_RANK over every
# candidate of its combo type. As window functions inside the listing they were
# recomputed over the whole table on every request — two sorts of ~200,000
# rows to return forty. The table only changes when something is scored, so
# the two sorted columns are kept here per state of the table and the listing
# does its ranking with a bisect: the same number, (rows strictly below) /
# (n - 1), NULLs first, and a percentile filter becomes a plain comparison on
# the indexed column.

_NULL_FIRST = float("-inf")
_RANKS_CACHE: Dict[str, tuple] = {}


class CandidateRanks:
    """Sorted score_total and inst_energy per combo type (NULL as -inf, which
    is where SQLite sorts it)."""

    def __init__(self, conn):
        names = ("score_total", "inst_energy")
        cols: Dict[str, Dict[str, list]] = {}
        for combo, *values in conn.execute(
                f"SELECT combo_type, {', '.join(names)} FROM mashup_candidates"):
            c = cols.setdefault(combo, {n: [] for n in names})
            for n, v in zip(names, values):
                c[n].append(_NULL_FIRST if v is None else v)
        for c in cols.values():
            for n in names:
                c[n].sort()
        self.cols = cols

    def rank(self, combo: str, column: str, value) -> Optional[float]:
        """PERCENT_RANK of ``value`` in its combo's ``column``; None for a
        combo with no rows (the LEFT JOIN's NULL)."""
        import bisect
        arr = (self.cols.get(combo) or {}).get(column)
        if not arr:
            return None
        if len(arr) == 1:
            return 0.0
        v = _NULL_FIRST if value is None else value
        return bisect.bisect_left(arr, v) / (len(arr) - 1)

    def _first_at(self, arr: list, p: float, scale: float = 1.0):
        """The smallest value whose percent rank, times ``scale``, is >= ``p``
        (None: no value reaches it). Ranks only rise along the sorted column,
        so a bisect over positions finds where they cross, and the value there
        is stepped forward until its own rank (its FIRST position) has."""
        import bisect
        n = len(arr)
        if n == 1:
            return arr[0] if 0.0 >= p else None
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if mid / (n - 1) * scale >= p:
                hi = mid
            else:
                lo = mid + 1
        while lo < n and bisect.bisect_left(arr, arr[lo]) / (n - 1) * scale < p:
            lo = bisect.bisect_right(arr, arr[lo])
        return arr[lo] if lo < n else None

    @staticmethod
    def _lit(text: str) -> str:
        return "'" + str(text).replace("'", "''") + "'"

    def at_least_sql(self, column: str, p: float, scale: float = 1.0) -> str:
        """SQL (on alias ``mc``, literals inline, no parameters) for
        ``COALESCE(PERCENT_RANK(column), 0) * scale >= p``."""
        if p <= 0:
            return "1"
        whens = []
        for combo, c in self.cols.items():
            v = self._first_at(c[column], p, scale)
            if v is not None:
                whens.append(f"WHEN {self._lit(combo)} THEN mc.{column} >= {v!r}")
        if not whens:
            return "0"
        return f"COALESCE(CASE mc.combo_type {' '.join(whens)} ELSE 0 END, 0)"

    def below_sql(self, column: str, p: float) -> str:
        """SQL for ``PERCENT_RANK(column) < p`` (a NULL ranks 0)."""
        if p <= 0:
            return "0"
        whens = []
        for combo, c in self.cols.items():
            v = self._first_at(c[column], p)
            whens.append(f"WHEN {self._lit(combo)} THEN 1" if v is None else
                         f"WHEN {self._lit(combo)} THEN "
                         f"(mc.{column} IS NULL OR mc.{column} < {v!r})")
        if not whens:
            return "0"
        return f"CASE mc.combo_type {' '.join(whens)} ELSE 0 END"


def candidate_ranks(db_path: Path = DB_PATH, conn=None) -> CandidateRanks:
    """The ranks for the table as it is now. The state is its row count, its
    newest id (ids are AUTOINCREMENT, never reused) and the sum of its totals
    (an upsert that rewrites a row in place moves that); reading it is an
    index scan, the rebuild one pass over two columns."""
    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        state = tuple(conn.execute(
            "SELECT COUNT(*), MAX(id), SUM(score_total) FROM mashup_candidates"
        ).fetchone())
        key = str(db_path)
        hit = _RANKS_CACHE.get(key)
        if hit is None or hit[0] != state:
            hit = (state, CandidateRanks(conn))
            _RANKS_CACHE[key] = hit
        return hit[1]
    finally:
        if own:
            conn.close()


def get_candidates_enriched(combo_type: str = "", min_score: float = 0.0,
                            limit: int = 100, vocal_song_id: Optional[int] = None,
                            inst_song_id: Optional[int] = None,
                            max_per_song: int = 0,
                            include_hidden: bool = False,
                            genre: str = "", era: str = "",
                            energy: str = "", bpm_band: str = "",
                            vocal_forward: bool = False,
                            max_effort: Optional[float] = None,
                            order: str = "score",
                            max_per_song_pair: int = 1,
                            search: str = "", offset: int = 0,
                            rated: str = "", key: str = "", key_tolerance: int = 0,
                            vocal_label: str = "", inst_label: str = "",
                            pairs: Optional[Sequence[Tuple[int, int]]] = None,
                            tier: str = "", dropin: Optional[bool] = None,
                            min_rule: Optional[float] = None,
                            extra: Optional[Tuple[Sequence[str], Sequence]] = None,
                            db_path: Path = DB_PATH) -> List[Dict]:
    """Scored candidates joined with song metadata for both sides:
    genre, release_year, plays, likes, a 0-1 popularity percentile
    (rank of plays + 2*likes across the library), and how many structure
    sections each side has (0 = structure not analysed yet).

    Pass vocal_song_id and/or inst_song_id to do a directed search — e.g.
    'which beds work under this acapella?' (vocal_song_id set).

    max_per_song > 0 caps how many times any one song may appear in the result,
    counting both sides (T3.4). One vocal that sits at 128 BPM in 8A otherwise
    owns the whole page, which makes a 50-row list worth about 8 real choices.
    include_hidden returns rows the user has hidden or excluded, for the UI that
    manages them.

    genre / era / energy / bpm_band / vocal_forward are the T3.5 filters, and
    they compose. All of them run in SQL: client-filtering a truncated 50 would
    search the top of the list rather than the library, which is the opposite of
    what a filter is for. See ERA_BANDS / BPM_BANDS / ENERGY_BANDS for the
    accepted values.

    max_effort (Phase C) keeps only pairs costing at most that much to build,
    0-1. The "Free builds only" chip passes 0.25 — pairs needing no meaningful
    stretch, no transpose, and with a trustworthy beat grid.

    order (Phase F) is "score" (best first) or "uncertain" — the pairs the
    scorer is least sure about, i.e. closest to a coin flip. With hundreds of
    thousands of viable pairs and maybe 200 keypresses of patience per session,
    spending them on rows the model is already confident about buys nothing;
    the uncertain ones are where a verdict carries the most information.

    It can also be one of SECTION_TERM_ORDERS — duration / voice /
    phrase — which ranks by that one section term. This runs in SQL for the
    same reason the filters do: re-sorting the page the server already
    truncated by score would rank a page, not a library.

    search matches either side's title or artist (case-insensitive substring),
    in SQL for the same reason: finding "Massive" in a client-side page of 40
    finds it only if it already ranked there.

    offset pages through the capped list: the cap is applied to the first
    offset + limit rows and the first `offset` are dropped, so page two is
    exactly what a longer page one would have continued with.

    rated is "rated" / "loved" (4-5 stars or a love verdict) / "unrated" — the
    first two are the list of keepers; a verdict on the pair with no sections
    stored counts for every section pairing of it. key + key_tolerance keep
    pairs that LAND within n Camelot steps of `key` — the vocal's key, since
    the bed is transposed to it (relative major/minor count as the same place,
    as in the Library's key filter). vocal_label / inst_label keep one section
    type per side ("chorus" over "drop").

    tier is a comma list of matcher/compat.TIERS ("strong,good") and
    order="tier" ranks by tier, then score. Both use compat.tier_sql — the
    card's confidence_tier in SQL, the close-call downgrade included — so they
    search the library, like every other filter here.

    dropin keeps only Drop-in pairs (True) or only the rest (False), by
    compat.dropin_sql — the card's `dropin` in SQL. order="score" ranks by the
    total plus `dropin_bonus` for a Drop-in (the stored total is untouched);
    order="easy", the dock's default, ranks by tier, Drop-ins first inside
    each tier, then that; order="dropin" lists Drop-ins first.

    extra is (clauses on alias ``mc``, their parameters) from brief_sql: the
    Find a match page's filters. They only narrow the list, never order it."""
    from config import current_float
    from matcher.compat import dropin_sql, parse_floor, parse_tiers, tier_sql
    from matcher.recipe import HARMONY_SURE
    offset = max(0, int(offset or 0))
    tiers = parse_tiers(tier)
    conn = get_conn(db_path)

    def _threshold(key: str, default):
        """A library threshold Score library wrote (recipe.harmony_unsure_below),
        read on this connection, not one of its own."""
        try:
            v = (get_pref(key, conn=conn) or {}).get("value")
            return default if v is None else float(v)
        except (TypeError, ValueError, sqlite3.Error):
            return default
    unsure_below = _threshold("harmony_unsure_below", HARMONY_SURE)
    ranks = candidate_ranks(db_path, conn=conn)
    # min_score gates on the PERCENTILE, not the raw composite — the same number
    # the row displays and the same one `tierFor` colours.
    #
    # These had drifted apart. The row has shown `score_percentile` since T3.5,
    # but "Min match 85%" filtered `score_total >= 0.85` — and the raw composite
    # is a weighted mean of five sub-scores that each floor at 0.25-0.5, so it
    # spans roughly [0.45, 0.95] and clusters near 0.78. The result was a control
    # that did nothing at all between 50 and 75 and then emptied the page,
    # against a column of percentages that ran the full 0-100. Two scales, one
    # label.
    # The percentile is a bisect over the cached column (candidate_ranks), so
    # the gate is a comparison on score_total, not a window over the table.
    where = [ranks.at_least_sql("score_total", float(min_score or 0.0))]
    params: list = []
    # The card's tier in SQL, on the same cached ranks.
    tier_expr = tier_sql(at_least=lambda pct: ranks.at_least_sql(
        "score_total", pct, scale=100.0)).replace("?", repr(float(unsure_below)))
    # The Drop-in rule in SQL, its one parameter (the unsure threshold) inline
    # so the expression can sit in the filter and the order alike.
    try:
        floor = parse_floor(get_pref("dropin_floor", conn=conn))
    except sqlite3.Error:
        floor = None
    dropin_expr = dropin_sql(floor).replace(
        "?", repr(float(unsure_below)))
    bonus = current_float("dropin_bonus")
    ranked_sql = (f"(mc.score_total + {bonus!r} * {dropin_expr})" if bonus > 0
                  else "mc.score_total")
    if dropin is not None:
        where.append(f"{dropin_expr} = {1 if dropin else 0}")
    if min_rule is not None:
        # The exploration pool (api/routes/mashups._with_exploration): rows the
        # learned model has scored whose RULE total is at least this.
        where.append("mc.model_prob IS NOT NULL AND mc.score_rule >= ?")
        params.append(float(min_rule))
    if extra is not None:
        where += list(extra[0])
        params += list(extra[1])
    if combo_type:
        where.append("mc.combo_type = ?")
        params.append(combo_type)
    if vocal_song_id is not None:
        where.append("mc.vocal_song_id = ?")
        params.append(vocal_song_id)
    if inst_song_id is not None:
        where.append("mc.inst_song_id = ?")
        params.append(inst_song_id)
    if pairs is not None:
        # Exactly these (vocal, bed) song pairs, in one query — a set's items.
        uniq = sorted({(int(v), int(i)) for v, i in pairs})
        if not uniq:
            return []
        where.append("(mc.vocal_song_id, mc.inst_song_id) IN (VALUES "
                     + ",".join("(?,?)" for _ in uniq) + ")")
        params += [x for pair in uniq for x in pair]
    if not include_hidden:
        where.append(
            "NOT EXISTS (SELECT 1 FROM pair_hidden h "
            "            WHERE h.vocal_song_id = mc.vocal_song_id "
            "              AND h.inst_song_id = mc.inst_song_id)")
        where.append(
            "NOT EXISTS (SELECT 1 FROM track_excluded x "
            "            WHERE x.song_id IN (mc.vocal_song_id, mc.inst_song_id))")

    # ── T3.5 filters ──────────────────────────────────────────────────────────
    # Genre and era match EITHER side: "show me the 2010s pairs" means a pair
    # with a 2010s record in it, not one where both tracks happen to be.
    if genre:
        where.append("(sv.genre LIKE ? OR si.genre LIKE ?)")
        params += [f"%{genre}%", f"%{genre}%"]
    if era:
        lo, hi = era_bounds(era)
        if lo is None:
            raise ValueError(f"era must be one of {sorted(ERA_BANDS)}")
        where.append(
            "((sv.release_year BETWEEN ? AND ?) OR (si.release_year BETWEEN ? AND ?))")
        params += [lo, hi, lo, hi]
    if bpm_band:
        lo, hi = bpm_bounds(bpm_band)
        if lo is None:
            raise ValueError(f"bpm_band must be one of {sorted(BPM_BANDS)}")
        # The vocal sets the target tempo — the bed is conformed to it.
        where.append("mc.vocal_bpm >= ? AND mc.vocal_bpm < ?")
        params += [lo, hi]
    if energy:
        lo, hi = ENERGY_BANDS.get(energy, (None, None))
        if lo is None:
            raise ValueError(f"energy must be one of {sorted(ENERGY_BANDS)}")
        # Ranked within the library rather than thresholded on a raw number:
        # spectral energy has no absolute meaning across masters.
        where.append(f"({ranks.at_least_sql('inst_energy', lo)}) AND "
                     f"({ranks.below_sql('inst_energy', hi)})")
    if max_effort is not None:
        # NULL score_effort means the row predates the column; a re-score fills
        # it in. Treat it as passing rather than hiding the whole library.
        where.append("(mc.score_effort IS NULL OR mc.score_effort <= ?)")
        params.append(float(max_effort))
    if rated:
        if rated not in RATED_FILTERS:
            raise ValueError(f"rated must be one of {sorted(RATED_FILTERS)}")
        judged = ("SELECT 1 FROM pair_feedback f "
                  " WHERE f.vocal_song_id = mc.vocal_song_id "
                  "   AND f.inst_song_id = mc.inst_song_id "
                  "   AND ((f.vocal_section IS NULL AND f.inst_section IS NULL) "
                  "        OR (COALESCE(f.vocal_section, -1) = COALESCE(mc.vocal_section_idx, -1) "
                  "            AND COALESCE(f.inst_section, -1) = COALESCE(mc.inst_section_idx, -1)))")
        if rated == "unrated":
            where.append(f"NOT EXISTS ({judged})")
        elif rated == "loved":
            where.append(f"EXISTS ({judged} AND (f.rating >= 4 OR f.verdict = 'love'))")
        else:
            where.append(f"EXISTS ({judged})")
    if key:
        parsed = _camelot_parts(key)
        if parsed is None:
            raise ValueError("key must be a Camelot code like 8A")
        n = ("CAST(substr(mc.vocal_camelot, 1, length(mc.vocal_camelot) - 1) "
             "AS INTEGER)")
        where.append(f"mc.vocal_camelot IS NOT NULL AND mc.vocal_camelot != '' "
                     f"AND MIN(ABS({n} - ?), 12 - ABS({n} - ?)) <= ?")
        params += [parsed[0], parsed[0], max(0, min(6, int(key_tolerance or 0)))]
    if vocal_label:
        where.append("mc.vocal_section_label = ?")
        params.append(vocal_label)
    if inst_label:
        where.append("mc.inst_section_label = ?")
        params.append(inst_label)
    if tiers:
        where.append(f"{tier_expr} IN ({','.join(str(t) for t in tiers)})")
    if search and search.strip():
        both = _two_track_query(search)
        if both:
            # "A + B": one side matches A and the other B, either way round —
            # "does Weightless work with Fireproof?" asked of the whole library.
            la, lb = (f"%{t}%" for t in both)
            side = "({t}.title LIKE ? OR {t}.artist LIKE ?)"
            where.append(f"(({side.format(t='sv')} AND {side.format(t='si')}) OR "
                         f"({side.format(t='sv')} AND {side.format(t='si')}))")
            params += [la, la, lb, lb, lb, lb, la, la]
        else:
            like = f"%{search.strip()}%"
            where.append("(sv.title LIKE ? OR sv.artist LIKE ? "
                         " OR si.title LIKE ? OR si.artist LIKE ?)")
            params += [like] * 4
    if vocal_forward:
        # The vocal presence of the section that will actually play, falling
        # back to the track's most vocal section when no pair was stored.
        where.append(
            f"""COALESCE(
                    (SELECT vocal_presence FROM sections
                      WHERE song_id = mc.vocal_song_id
                        AND section_index = mc.vocal_section_idx),
                    -- An allin1 pairing names a section in that table (§7).
                    (SELECT vocal_presence FROM sections_allin1
                      WHERE song_id = mc.vocal_song_id
                        AND section_index = mc.vocal_section_idx LIMIT 1),
                    (SELECT MAX(vocal_presence) FROM sections
                      WHERE song_id = mc.vocal_song_id)
                ) >= {VOCAL_FORWARD_MIN}""")

    # "uncertain" ranks by the learned model's distance from a coin flip
    # (model_prob, matcher/learning.py). A row the model has not scored has
    # no probability to be uncertain about, so it sorts last — asking for the
    # model's blind spots when there is no model should return nothing
    # useful, not an arbitrary order dressed up as one.
    if order == "uncertain":
        order_sql = ("CASE WHEN mc.model_prob IS NOT NULL THEN ABS(mc.model_prob - 0.5) "
                     "ELSE 9 END ASC, mc.score_total DESC, mc.id")
    elif order in SECTION_TERM_ORDERS:
        # One section term at a time, for "show me the pairs whose phrasing
        # agrees" regardless of what the composite made of them. NULLs sort
        # last rather than as zero: an unmeasured term is a pair scored before
        # the column existed (the hatched bar in the dock), not a bad one.
        col = SECTION_TERM_ORDERS[order]
        order_sql = (f"(mc.{col} IS NULL) ASC, mc.{col} DESC, "
                     "mc.score_total DESC")
    elif order == "tier":
        order_sql = f"{tier_expr} ASC, mc.score_total DESC, mc.id"
    elif order == "easy":
        # Easy first: the tier, Drop-ins pinned first inside it, then the
        # score (which is already fit − effort).
        order_sql = (f"{tier_expr} ASC, {dropin_expr} DESC, "
                     f"{ranked_sql} DESC, mc.score_total DESC, mc.id")
    elif order == "dropin":
        order_sql = f"{dropin_expr} DESC, mc.score_total DESC, mc.id"
    else:
        # A total order once it is computed (the id settles ties), so the
        # bounded listing returns exactly what the whole table would.
        order_sql = (f"{ranked_sql} DESC, mc.score_total DESC"
                     + (", mc.id" if bonus > 0 else ""))

    # A list scoped to one track (and not to one combo type) lists its vocal
    # pairs before any instrumental-over-instrumental row of the same songs:
    # those carry no sections, are never Drop-ins and answer a question the
    # dock is rarely asked. They stay listed, after. A scoped list is never
    # bounded (_bounded_listing), so a leading key cannot drop rows.
    if not combo_type and (vocal_song_id is not None or inst_song_id is not None):
        order_sql = ("(mc.combo_type <> 'vocal_over_instrumental') ASC, "
                     + order_sql)

    # The cap is a greedy pass over the ranked rows, so it needs more rows than
    # it will return. Fetching everything would mean 90k rows through the join
    # on a big library; this pool is enough to fill `limit` unless one song
    # dominates far beyond the cap, and the shortfall is visible as a short page
    # rather than a wrong one.
    want = limit + offset
    fetch = want if max_per_song <= 0 else min(max(want * 20, 200), 5000)
    params.append(fetch)
    sql = lambda extra: (  # noqa: E731 — the one query, with an optional bound
        f"""WITH pop AS (
                SELECT id,
                       PERCENT_RANK() OVER (ORDER BY (plays + 2 * likes)) AS popularity
                FROM songs
            )
            SELECT mc.*,
                   sv.genre        AS vocal_genre,
                   sv.release_year AS vocal_year,
                   sv.plays        AS vocal_plays,
                   sv.likes        AS vocal_likes,
                   pv.popularity   AS vocal_popularity,
                   si.genre        AS inst_genre,
                   si.release_year AS inst_year,
                   si.plays        AS inst_plays,
                   si.likes        AS inst_likes,
                   pi.popularity   AS inst_popularity,
                   (SELECT sl.text FROM section_lines sl
                     WHERE sl.song_id = mc.vocal_song_id
                       AND sl.anchor_sec >= mc.vocal_section_start
                       AND sl.anchor_sec < mc.vocal_section_end
                     ORDER BY sl.anchor_sec LIMIT 1) AS vocal_section_line,
                   -- How many section pairings of these two songs are stored,
                   -- and where this one ranks among them (1 = best score): the
                   -- dock's card shows one and steps through the rest
                   -- (GET /api/mashups/pairings).
                   (SELECT COUNT(*) FROM mashup_candidates x
                     WHERE x.vocal_song_id = mc.vocal_song_id
                       AND x.inst_song_id = mc.inst_song_id
                       AND x.combo_type = mc.combo_type) AS pairing_count,
                   (SELECT COUNT(*) + 1 FROM mashup_candidates x
                     WHERE x.vocal_song_id = mc.vocal_song_id
                       AND x.inst_song_id = mc.inst_song_id
                       AND x.combo_type = mc.combo_type
                       AND x.score_total > mc.score_total) AS pairing_rank,
                   (SELECT COUNT(*) FROM sections WHERE song_id = mc.vocal_song_id)
                       AS vocal_section_count,
                   (SELECT COUNT(*) FROM sections WHERE song_id = mc.inst_song_id)
                       AS inst_section_count,
                   -- Labels for the winning section pair (T3.3). Joined rather
                   -- than stored: the row already pins the times the preview
                   -- plays, and the label is only there to read.
                   -- An allin1 pairing's indexes name sections_allin1 rows
                   -- (§7), which this join cannot see: the label stored on
                   -- the row at scoring time stands in.
                   COALESCE((SELECT label FROM sections
                     WHERE song_id = mc.vocal_song_id
                       AND section_index = mc.vocal_section_idx),
                     mc.vocal_section_label)
                       AS vocal_section_label,
                   COALESCE((SELECT label FROM sections
                     WHERE song_id = mc.inst_song_id
                       AND section_index = mc.inst_section_idx),
                     mc.inst_section_label)
                       AS inst_section_label,
                   -- Joined live rather than frozen onto the candidate row, so a
                   -- re-analysis updates the ⚠ flag without needing a re-score.
                   -- Prefer the stem the match was scored on, fall back to full.
                   (SELECT key_confidence FROM features
                     WHERE song_id = mc.vocal_song_id
                       AND stem_type IN ('vocals', 'full')
                     ORDER BY CASE stem_type WHEN 'vocals' THEN 0 ELSE 1 END
                     LIMIT 1) AS vocal_key_confidence,
                   (SELECT key_confidence FROM features
                     WHERE song_id = mc.inst_song_id
                       AND stem_type IN ('instrumental', 'full')
                     ORDER BY CASE stem_type WHEN 'instrumental' THEN 0 ELSE 1 END
                     LIMIT 1) AS inst_key_confidence
            FROM mashup_candidates mc
            LEFT JOIN songs sv ON sv.id = mc.vocal_song_id
            LEFT JOIN songs si ON si.id = mc.inst_song_id
            LEFT JOIN pop pv   ON pv.id = mc.vocal_song_id
            LEFT JOIN pop pi   ON pi.id = mc.inst_song_id
            WHERE {' AND '.join(where + extra)}
            ORDER BY {order_sql}
            LIMIT ?""")
    rows = None
    bonus_order = order == "score" and bonus > 0
    if (bonus_order or order in ("easy", "dropin", "tier")) \
            and vocal_song_id is None and inst_song_id is None and pairs is None:
        rows = _bounded_listing(conn, sql, params, fetch, order, bonus, ranks,
                                combo_type, dropin_expr, tier_expr)
    if rows is None:
        rows = conn.execute(sql([]), params).fetchall()
    conn.close()
    # The track a directed search is scoped to is on every row, so it must not
    # count towards the cap — counted, it used up its share on the first three
    # rows and "beds for this vocal" stopped at three.
    scoped = {s for s in (vocal_song_id, inst_song_id) if s is not None}
    out = _cap_per_song([_listed(r) for r in rows], max_per_song, want,
                        max_per_song_pair, exempt=scoped)[offset:]
    # Where each pair sits among the other pairs OF ITS KIND, and how hard its
    # bed hits relative to the rest. A raw composite reads ~78% for nearly
    # everything, which says nothing about whether this pair is good *for this
    # library*; the rank does. Over the whole table, so filtering does not
    # rescale it, and per combo type: ranking a vocal-over-bed pair against
    # instrumental-over-instrumental pairs would make the best row read ~84th.
    for r in out:
        r["score_percentile"] = ranks.rank(r["combo_type"], "score_total",
                                           r.get("score_total"))
        r["energy_pct"] = ranks.rank(r["combo_type"], "inst_energy",
                                     r.get("inst_energy"))
    return out


# ── A computed order over the whole library (readme §5.7, "Listing") ──────────
#
# The default dock order (easy: tier, Drop-ins, score), the Drop-in bonus, the
# tier and Drop-in orders all sort on an expression, which no index serves, so
# SQLite would build every row of the table — correlated subqueries included —
# to return forty. Every one of them is bounded by score_total from below: a
# row under a score L can only reach a key a row at L could reach. So the
# query runs first over the top slice (score_total >= L, an index range), and
# its answer is kept only when its last row provably outranks anything under
# L; otherwise the slice widens, and the last resort is the whole table. The
# rows are the ones the unbounded query returns (tests/test_slot_dropin.py).

_BOUND_POOLS = (4, 32)        # slice sizes, in multiples of the rows fetched


def _listed(row) -> Dict:
    d = dict(row)
    d.pop("_dropin", None)
    d.pop("_tier", None)
    return d


def _tier_below(ranks: "CandidateRanks", combo: str, bound: float) -> Optional[int]:
    """The smallest tier any row of ``combo`` scoring under ``bound`` can
    have — the tier of the best score under it (a downgrade only raises a
    tier). None when no row of that combo scores under it."""
    import bisect
    from matcher.compat import TIER_MIN_PCT, TIERS
    arr = ranks.cols[combo]["score_total"]
    k = bisect.bisect_left(arr, bound) - 1
    if k < 0:
        return None
    p = ranks.rank(combo, "score_total", arr[k]) or 0.0
    for i, name in enumerate(TIERS[:-1]):
        if p * 100.0 >= TIER_MIN_PCT[name]:
            return i
    return len(TIERS) - 1


def _bounded_listing(conn, sql, params, fetch, order, bonus, ranks, combo_type,
                     dropin_expr, tier_expr):
    """The listing over the top slice of each combo type's scores, or None to
    run it whole.

    A row of combo c under its bound L_c ranks after the slice's last row
    when, for every c that has rows under its bound:
      score  — the last key reaches L_c + the bonus (only a vocal pair can be
               a Drop-in and take it);
      dropin — the last row is a Drop-in;
      tier   — the last tier is below c's best tier under L_c, or equal with
               a score at or over L_c;
      easy   — the same, where at an equal tier a Drop-in last row needs
               nothing more and a plain one needs c to be unable to hold
               Drop-ins and its score at or over L_c."""
    combos = [combo_type] if combo_type else list(ranks.cols)
    combos = [c for c in combos if c in ranks.cols]
    if not combos:
        return None
    marks = f", {dropin_expr} AS _dropin, {tier_expr} AS _tier"
    for pool in _BOUND_POOLS:
        bounds = {}
        for c in combos:
            arr = ranks.cols[c]["score_total"]
            if pool * fetch < len(arr) and arr[len(arr) - pool * fetch] != float("-inf"):
                bounds[c] = arr[len(arr) - pool * fetch]
        if not bounds:
            return None                 # nothing to leave out: run it whole
        parts = [f"(mc.combo_type = {CandidateRanks._lit(c)}"
                 + (f" AND mc.score_total >= {bounds[c]!r})" if c in bounds else ")")
                 for c in combos]
        q = sql([f"({' OR '.join(parts)})"]).replace(
            "SELECT mc.*,", f"SELECT mc.*{marks},", 1)
        rows = conn.execute(q, params).fetchall()
        if len(rows) < fetch:
            continue                    # rows under a bound may fill the page
        last = rows[-1]
        drop = bool(last["_dropin"])
        score = last["score_total"]
        if score is None:
            continue
        ok = True
        for c, bound in bounds.items():
            can_drop = c == "vocal_over_instrumental"
            if order == "score":
                ok = (score + (bonus if drop else 0.0)
                      >= bound + (bonus if can_drop else 0.0) + 1e-9)
            elif order == "dropin":
                ok = drop
            else:
                t_ex = _tier_below(ranks, c, bound)
                if t_ex is None:
                    continue
                if last["_tier"] < t_ex:
                    ok = True
                elif last["_tier"] > t_ex:
                    ok = False
                elif order == "tier":
                    ok = score >= bound
                else:
                    ok = drop or (not can_drop and score >= bound)
            if not ok:
                break
        if ok:
            return rows
    return None


# ── T3.5 filter vocabularies ─────────────────────────────────────────────────
#
# Bands rather than free ranges: "2010s", "125-134" and "high energy" are how
# the user already thinks about a library, and a chip that cycles four values is
# faster to drive than two number inputs.

ERA_BANDS: Dict[str, tuple] = {
    "2020s": (2020, 2099),
    "2010s": (2010, 2019),
    "2000s": (2000, 2009),
    "1990s": (1990, 1999),
    # Lower bound 1, not 0: release_year is 0 for a track whose upload date
    # never resolved, and "unknown" is not "old".
    "pre-1990": (1, 1989),
}

# Half-open [lo, hi). The break points are DJ conventions, not arithmetic:
# 124-128 is house, 140/174 is where dubstep and drum & bass live.
BPM_BANDS: Dict[str, tuple] = {
    "<100": (0.0, 100.0),
    "100-124": (100.0, 125.0),
    "125-134": (125.0, 135.0),
    "135-149": (135.0, 150.0),
    "150+": (150.0, 1000.0),
}

# Percentile bands of the bed's energy within the library.
ENERGY_BANDS: Dict[str, tuple] = {
    "low": (0.0, 0.34),
    "mid": (0.34, 0.67),
    "high": (0.67, 1.01),
}

# A section the separator found this much voice in is one you can hear over a
# bed. Matches the vocal-presence scale sections are scored on.
VOCAL_FORWARD_MIN = 0.6


def era_bounds(era: str) -> tuple:
    return ERA_BANDS.get(era, (None, None))


def bpm_bounds(band: str) -> tuple:
    return BPM_BANDS.get(band, (None, None))


RATED_FILTERS = ("rated", "loved", "unrated")


def _camelot_parts(code: str):
    import re as _re
    m = _re.fullmatch(r"\s*(1[0-2]|[1-9])\s*([ABab])\s*", code or "")
    return (int(m.group(1)), m.group(2).upper()) if m else None


# ── Find a match (GET /api/mashups/suggest) ──────────────────────────────────

# The tempo a mashup is felt at: the bed is conformed to the vocal's BPM, so a
# bed read at half or double time (match.effective_bpm: the nearest of the
# three readings, as it stands on a tie) keeps its own pulse at twice or half
# the vocal's.
_FELT_BPM_SQL = """(CASE
    WHEN mc.inst_bpm IS NULL OR mc.inst_bpm <= 0 THEN mc.vocal_bpm
    WHEN ABS(mc.vocal_bpm - mc.inst_bpm / 2.0) < ABS(mc.vocal_bpm - mc.inst_bpm)
     AND ABS(mc.vocal_bpm - mc.inst_bpm / 2.0) <= ABS(mc.vocal_bpm - mc.inst_bpm * 2.0)
    THEN mc.vocal_bpm * 2.0
    WHEN ABS(mc.vocal_bpm - mc.inst_bpm * 2.0) < ABS(mc.vocal_bpm - mc.inst_bpm)
    THEN mc.vocal_bpm / 2.0
    ELSE mc.vocal_bpm END)"""

# A record can be loud and its breakdown still calm: a "high" brief leaves
# these bed sections out whatever the record's own energy.
CALM_BED_LABELS = ("intro", "outro", "breakdown")


def _genre_words(name: Optional[str]) -> frozenset:
    """A genre as its words, so "Drum & Bass" is "Drum n Bass", "House" finds
    "Deep House", and "Rap" does not find "Trap"."""
    import re as _re
    return frozenset(w for w in _re.findall(r"\w+", (name or "").casefold())
                     if w not in ("n", "and"))


def _song_genres(conn) -> List[Tuple[int, List[str]]]:
    """(song id, its genre names) for every song: what its upload says, and
    the style the analysis heard (compat.top_style: the pair card's genre)."""
    out = []
    for r in conn.execute(
            """SELECT s.id, s.genre,
                      CASE WHEN json_valid(f.tags_json)
                           THEN json_extract(f.tags_json, '$.genre[0].label') END AS style
                 FROM songs s
                 LEFT JOIN features f ON f.song_id = s.id AND f.stem_type = 'full'"""):
        style = str(r["style"]).split("---", 1)[-1] if r["style"] else None
        out.append((r["id"], [g for g in (r["genre"], style) if g and g.strip()]))
    return out


def songs_of_genre(genre: str, db_path: Path = DB_PATH) -> List[int]:
    want = _genre_words(genre)
    if not want:
        return []
    conn = get_conn(db_path)
    try:
        return [sid for sid, names in _song_genres(conn)
                if any(want <= _genre_words(n) for n in names)]
    finally:
        conn.close()


def brief_sql(song_ids: Optional[Sequence[int]] = None,
              bpm: Optional[Tuple[float, float]] = None,
              driving: bool = False) -> Tuple[List[str], list]:
    """get_candidates_enriched's ``extra`` for a Find a match brief: pairs with
    one of ``song_ids`` on either side, a tempo inside ``bpm`` (the vocal's, or
    the bed's pulse when it plays at half or double time), and with ``driving``
    no calm bed section. Always: a pair that can be heard (its stems exist, so
    not a provisional row) of two songs never judged together, whichever of
    their sections the judgement was on."""
    where = ["mc.scorer <> 'provisional'",
             "NOT EXISTS (SELECT 1 FROM pair_feedback f "
             "            WHERE f.vocal_song_id = mc.vocal_song_id "
             "              AND f.inst_song_id = mc.inst_song_id)"]
    params: list = []
    if song_ids is not None:
        ids = json.dumps([int(i) for i in song_ids])
        where.append("(mc.vocal_song_id IN (SELECT value FROM json_each(?)) "
                     "OR mc.inst_song_id IN (SELECT value FROM json_each(?)))")
        params += [ids, ids]
    if bpm is not None:
        where.append(f"(mc.vocal_bpm BETWEEN ? AND ? OR {_FELT_BPM_SQL} BETWEEN ? AND ?)")
        params += [bpm[0], bpm[1], bpm[0], bpm[1]]
    if driving:
        marks = ",".join("?" * len(CALM_BED_LABELS))
        where.append(f"COALESCE(mc.inst_section_label, '') NOT IN ({marks})")
        params += list(CALM_BED_LABELS)
    return where, params


def brief_options(db_path: Path = DB_PATH) -> Dict:
    """What a brief can ask of this library: how many vocal pairs are ready to
    hear, their tempo range, and every genre with the number of paired songs
    it finds (songs_of_genre's rule), commonest first."""
    conn = get_conn(db_path)
    try:
        ready = ("FROM mashup_candidates WHERE combo_type = 'vocal_over_instrumental' "
                 "AND scorer <> 'provisional'")
        n, lo, hi = conn.execute(
            f"SELECT COUNT(*), MIN(vocal_bpm), MAX(vocal_bpm) {ready}").fetchone()
        paired = {r[0] for r in conn.execute(
            f"SELECT vocal_song_id {ready} UNION SELECT inst_song_id {ready}")}
        songs = [names for sid, names in _song_genres(conn) if sid in paired]
    finally:
        conn.close()
    spelled: Dict[frozenset, Dict[str, int]] = {}
    for names in songs:
        for x in names:
            k = _genre_words(x)
            if k:
                by = spelled.setdefault(k, {})
                by[x.strip()] = by.get(x.strip(), 0) + 1
    # Songs share a few sets of names, so each set is matched once.
    sets: Dict[frozenset, int] = {}
    for names in songs:
        ks = frozenset(_genre_words(x) for x in names)
        sets[ks] = sets.get(ks, 0) + 1
    counted = {k: sum(c for ks, c in sets.items() if any(k <= other for other in ks))
               for k in spelled}
    genres = [{"genre": min(by, key=lambda x: (-by[x], x)), "songs": counted[k]}
              for k, by in spelled.items()]
    genres.sort(key=lambda g: (-g["songs"], g["genre"].casefold()))
    return {"pairs": n, "bpm_min": lo, "bpm_max": hi, "genres": genres,
            "energy_bands": list(ENERGY_BANDS)}


def candidate_filter_options(combo_type: str = "",
                             db_path: Path = DB_PATH) -> Dict[str, list]:
    """Which filter values actually match something, so the chips only offer
    what this library contains. A Genre chip listing 40 genres the user has none
    of is worse than no chip."""
    conn = get_conn(db_path)
    where = "WHERE mc.combo_type = ?" if combo_type else ""
    args = (combo_type,) if combo_type else ()
    genres = conn.execute(
        f"""SELECT g AS genre, COUNT(*) AS n FROM (
                SELECT sv.genre AS g FROM mashup_candidates mc
                  JOIN songs sv ON sv.id = mc.vocal_song_id {where}
                UNION ALL
                SELECT si.genre AS g FROM mashup_candidates mc
                  JOIN songs si ON si.id = mc.inst_song_id {where}
            )
            WHERE g IS NOT NULL AND g != ''
            GROUP BY g ORDER BY n DESC, g""",
        args * 2).fetchall()
    years = conn.execute(
        """SELECT MIN(release_year) AS lo, MAX(release_year) AS hi
           FROM songs WHERE release_year > 0""").fetchone()
    labels = {}
    for side in ("vocal", "inst"):
        labels[side] = [r[0] for r in conn.execute(
            f"""SELECT mc.{side}_section_label, COUNT(*) AS n FROM mashup_candidates mc
                {where + ' AND' if where else 'WHERE'} mc.{side}_section_label IS NOT NULL
                GROUP BY 1 ORDER BY n DESC""", args).fetchall()]
    conn.close()
    lo, hi = (years["lo"], years["hi"]) if years else (None, None)
    eras = [name for name, (a, b) in ERA_BANDS.items()
            if lo is not None and not (hi < a or lo > b)]
    return {
        "genres": [dict(r) for r in genres],
        "eras": eras,
        "bpm_bands": list(BPM_BANDS),
        "energy_bands": list(ENERGY_BANDS),
        "vocal_labels": labels["vocal"],
        "inst_labels": labels["inst"],
    }


def _cap_per_song(rows: List[Dict], max_per_song: int, limit: int,
                  max_per_song_pair: int = 1, exempt=()) -> List[Dict]:
    """Keep the best `limit` rows in which no song appears more than
    `max_per_song` times, counting appearances on either side.

    Greedy down the ranked list: the top pair is always kept, and a song only
    loses a row once it already has its share of better ones. Done here rather
    than with a window function because the cap spans both columns — a song can
    be the vocal in one row and the bed in the next, and SQL would have to
    partition by one or the other.

    `max_per_song_pair` caps how many SECTION pairings of the same two songs may
    appear (E.3). The scorer now emits a row per section pairing, so without
    this one song pair could take three of the top ten with what is, to a
    browsing eye, the same suggestion three times. The extra pairings are still
    in the table and still reachable by seeding on either track.

    `exempt` songs never count towards `max_per_song`: a list scoped to one
    track has that track on every row."""
    if max_per_song <= 0 and max_per_song_pair <= 0:
        return rows[:limit]
    seen: Dict[int, int] = {}
    seen_pair: Dict[tuple, int] = {}
    kept: List[Dict] = []
    for row in rows:
        v, i = row["vocal_song_id"], row["inst_song_id"]
        if max_per_song_pair > 0 and seen_pair.get((v, i), 0) >= max_per_song_pair:
            continue
        if max_per_song > 0 and any(seen.get(x, 0) >= max_per_song
                                    for x in (v, i) if x not in exempt):
            continue
        seen[v] = seen.get(v, 0) + 1
        seen[i] = seen.get(i, 0) + 1
        seen_pair[(v, i)] = seen_pair.get((v, i), 0) + 1
        kept.append(row)
        if len(kept) >= limit:
            break
    return kept


def best_bed_per_vocal(combo_type: str = "vocal_over_instrumental",
                       per_vocal: int = 1, limit: int = 50,
                       min_score: float = 0.0,
                       db_path: Path = DB_PATH) -> List[Dict]:
    """One (or `per_vocal`) best bed for each vocal — the 'what can I do with
    each of my acapellas?' view (T3.4).

    A flat ranked list answers "what is the best pair in the library", which is
    one question asked fifty times. This answers a different one, and it is the
    view that makes a big library feel navigable: every vocal gets a turn,
    ordered by how good its best option is.

    Hidden pairs and excluded tracks are filtered out here too."""
    conn = get_conn(db_path)
    ranks = candidate_ranks(db_path, conn=conn)
    pct_sql = ranks.at_least_sql("score_total", float(min_score or 0.0))
    rows = conn.execute(
        f"""WITH ranked AS (
               SELECT mc.*,
                      ROW_NUMBER() OVER (PARTITION BY mc.vocal_song_id
                                         ORDER BY mc.score_total DESC) AS bed_rank,
                      MAX(mc.score_total) OVER (PARTITION BY mc.vocal_song_id)
                          AS vocal_best_score
               FROM mashup_candidates mc
               WHERE mc.combo_type = ?
                 -- Percentile, matching the flat list and the number the row
                 -- shows. See get_candidates_enriched.
                 AND {pct_sql}
                 AND NOT EXISTS (SELECT 1 FROM pair_hidden h
                                  WHERE h.vocal_song_id = mc.vocal_song_id
                                    AND h.inst_song_id = mc.inst_song_id)
                 AND NOT EXISTS (SELECT 1 FROM track_excluded x
                                  WHERE x.song_id IN (mc.vocal_song_id,
                                                      mc.inst_song_id))
           )
           SELECT * FROM ranked
           WHERE bed_rank <= ?
           ORDER BY vocal_best_score DESC, vocal_song_id, bed_rank
           LIMIT ?""",
        (combo_type, max(1, per_vocal), max(1, limit)),
    ).fetchall()
    conn.close()
    out = [dict(r) for r in rows]
    for r in out:
        r["score_percentile"] = ranks.rank(r["combo_type"], "score_total",
                                           r.get("score_total"))
    return out


# ── Hidden pairs / excluded tracks (T3.4) ────────────────────────────────────

def hide_pair(vocal_song_id: int, inst_song_id: int,
              db_path: Path = DB_PATH) -> None:
    """Never show this exact pairing again. Survives 'Score library'."""
    conn = get_conn(db_path)
    conn.execute(
        "INSERT OR IGNORE INTO pair_hidden (vocal_song_id, inst_song_id) "
        "VALUES (?,?)", (vocal_song_id, inst_song_id))
    conn.commit()
    conn.close()


def unhide_pair(vocal_song_id: int, inst_song_id: int,
                db_path: Path = DB_PATH) -> None:
    conn = get_conn(db_path)
    conn.execute(
        "DELETE FROM pair_hidden WHERE vocal_song_id=? AND inst_song_id=?",
        (vocal_song_id, inst_song_id))
    conn.commit()
    conn.close()


def exclude_track(song_id: int, db_path: Path = DB_PATH) -> None:
    """Drop this track from Discover entirely, on either side of a pair."""
    conn = get_conn(db_path)
    conn.execute("INSERT OR IGNORE INTO track_excluded (song_id) VALUES (?)",
                 (song_id,))
    conn.commit()
    conn.close()


def include_track(song_id: int, db_path: Path = DB_PATH) -> None:
    conn = get_conn(db_path)
    conn.execute("DELETE FROM track_excluded WHERE song_id=?", (song_id,))
    conn.commit()
    conn.close()


def list_hidden(db_path: Path = DB_PATH) -> Dict[str, List[Dict]]:
    """Everything the user has suppressed, with titles so the UI can offer it
    back. A hidden pair with no title left is a track that has since been
    deleted; the row stays harmless."""
    conn = get_conn(db_path)
    pairs = conn.execute(
        """SELECT h.vocal_song_id, h.inst_song_id, h.created_at,
                  sv.title AS vocal_title, si.title AS inst_title
           FROM pair_hidden h
           LEFT JOIN songs sv ON sv.id = h.vocal_song_id
           LEFT JOIN songs si ON si.id = h.inst_song_id
           ORDER BY h.id DESC""").fetchall()
    tracks = conn.execute(
        """SELECT x.song_id, x.created_at, s.title, s.artist
           FROM track_excluded x
           LEFT JOIN songs s ON s.id = x.song_id
           ORDER BY x.rowid DESC""").fetchall()
    conn.close()
    return {"pairs": [dict(r) for r in pairs],
            "tracks": [dict(r) for r in tracks]}


def get_candidates_for_song(song_id: int, role: str = "vocal",
                             combo_type: str = "",
                             db_path: Path = DB_PATH) -> List[Dict]:
    """
    Get all candidates where this song appears as either the vocal or instrumental.
    role:       'vocal' | 'instrumental'
    combo_type: optional filter — 'vocal_over_instrumental' | 'instrumental_over_instrumental'
    """
    col = "vocal_song_id" if role == "vocal" else "inst_song_id"
    conn = get_conn(db_path)
    if combo_type:
        rows = conn.execute(
            f"""SELECT * FROM mashup_candidates
                WHERE {col}=? AND combo_type=?
                ORDER BY score_total DESC""",
            (song_id, combo_type)
        ).fetchall()
    else:
        rows = conn.execute(
            f"SELECT * FROM mashup_candidates WHERE {col}=? ORDER BY score_total DESC",
            (song_id,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ── App preferences ──────────────────────────────────────────────────────────
# A tiny JSON key/value store for user-owned scraps of state that settings.json
# cannot hold: `config.save_settings` ignores empty values, so nothing written
# there is ever removable. Values are whole dicts so a caller stores one
# coherent record rather than a spray of flat keys.


def set_pref(key: str, value: Dict, db_path: Path = DB_PATH) -> Dict:
    """Store (or replace) one preference. Returns the value as stored."""
    clean = (key or "").strip()
    if not clean:
        raise ValueError("pref key is required")
    if not isinstance(value, dict):
        raise ValueError("pref value must be a dict")
    conn = get_conn(db_path)
    try:
        conn.execute(
            """INSERT INTO app_prefs (key, value, updated_at)
               VALUES (?, ?, datetime('now'))
               ON CONFLICT(key) DO UPDATE SET
                   value=excluded.value, updated_at=excluded.updated_at""",
            (clean, json.dumps(value, ensure_ascii=False)))
        conn.commit()
    finally:
        conn.close()
    return dict(value)


def pairs_freshness(db_path: Path = DB_PATH) -> Dict:
    """Whether the scored pairs still describe the library.

    changed_tracks counts analysed tracks whose scoring inputs changed after
    the last successful "Score library" run started (songs.pairs_input_at).
    never_scored is true when no run has finished and there is something to
    pair; a library scored before this was recorded counts as scored, with no
    change known.

    `last_scored_at` is the run's `app_prefs.last_score.started_at`. It was
    MAX(mashup_candidates.scored_at), a full scan of a 31 MB table on a route
    the dock polls every 20 s, for a value one pref row already holds."""
    last = get_pref("last_score", db_path=db_path) or {}
    started = last.get("started_at")
    conn = get_conn(db_path)
    try:
        analysed = conn.execute(
            "SELECT COUNT(*) FROM songs WHERE status='analysed'").fetchone()[0]
        has_pairs = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM mashup_candidates)").fetchone()[0]
        changed = 0
        if started:
            changed = conn.execute(
                "SELECT COUNT(*) FROM songs WHERE status='analysed' "
                "AND pairs_input_at IS NOT NULL AND pairs_input_at > ?",
                (started,)).fetchone()[0]
    finally:
        conn.close()
    return {
        "last_score_started_at": started,
        "last_scored_at": started,
        "changed_tracks": int(changed),
        "never_scored": bool(not started and not has_pairs and analysed >= 2),
        "analysed_tracks": int(analysed),
    }


def get_pref(key: str, db_path: Path = DB_PATH, conn=None) -> Optional[Dict]:
    """One preference, or None. A row whose JSON no longer parses reads as
    absent rather than raising — a corrupt scrap of UI state must not be able to
    take down the route that reads it. ``conn``: read on a connection the
    caller already holds (never opened or closed here)."""
    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT value FROM app_prefs WHERE key=?",
                           ((key or "").strip(),)).fetchone()
    finally:
        if own:
            conn.close()
    if not row:
        return None
    try:
        parsed = json.loads(row["value"])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def clear_pref(key: str, db_path: Path = DB_PATH) -> bool:
    """Remove one preference. False if it was not set."""
    conn = get_conn(db_path)
    try:
        cur = conn.execute("DELETE FROM app_prefs WHERE key=?",
                           ((key or "").strip(),))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


# ── Crates (Discovery shortlists) ────────────────────────────────────────────
# The local answer to "manipulate a playlist". A crate item does not require the
# track to be in the library: you shortlist while browsing SoundCloud and decide
# what to actually download later, which is the whole point of the surface.


def create_crate(name: str, note: str = "", db_path: Path = DB_PATH) -> Dict:
    """Create a crate. Names are unique, so this raises on a duplicate rather
    than silently handing back someone else's crate."""
    clean = (name or "").strip()
    if not clean:
        raise ValueError("crate name is required")
    conn = get_conn(db_path)
    try:
        cur = conn.execute("INSERT INTO crates (name, note) VALUES (?, ?)",
                           (clean, (note or "").strip()))
        conn.commit()
        return {"id": cur.lastrowid, "name": clean, "note": (note or "").strip()}
    finally:
        conn.close()


def get_or_create_crate(name: str, note: str = "", db_path: Path = DB_PATH) -> Dict:
    """The crate with this name, made if it is not there yet.

    Create-or-get rather than create, because this is what "save this import as
    a group" needs: re-importing the rest of a playlist a week later must land in
    the same group rather than 409ing on the UNIQUE(name) that create_crate
    deliberately raises on. Matching is case-insensitive, so "Bootie 21" and
    "bootie 21" are one shelf — a name is a label a person typed, not a key."""
    clean = (name or "").strip()
    if not clean:
        raise ValueError("crate name is required")
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM crates WHERE name = ? COLLATE NOCASE", (clean,)).fetchone()
    finally:
        conn.close()
    if row:
        return dict(row)
    return create_crate(clean, note, db_path=db_path)


def list_crates(db_path: Path = DB_PATH) -> List[Dict]:
    """Every crate with its item count and how many of those are ingested.

    The two counts are what the UI needs to say "12 tracks, 5 in library" without
    a second query per crate."""
    conn = get_conn(db_path)
    rows = conn.execute(
        """SELECT c.*,
                  COUNT(i.id)                             AS item_count,
                  COALESCE(SUM(i.song_id IS NOT NULL), 0) AS ingested_count
             FROM crates c
             LEFT JOIN crate_items i ON i.crate_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.id DESC""").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_crate(crate_id: int, db_path: Path = DB_PATH) -> Optional[Dict]:
    """One crate plus its items in order, each carrying the library status of the
    song it maps to (a NULL song_id means "not ingested yet")."""
    conn = get_conn(db_path)
    try:
        crate = conn.execute("SELECT * FROM crates WHERE id=?", (crate_id,)).fetchone()
        if not crate:
            return None
        items = conn.execute(
            """SELECT i.*, s.status AS song_status, s.last_error AS song_error
                 FROM crate_items i
                 LEFT JOIN songs s ON s.id = i.song_id
                WHERE i.crate_id = ?
                ORDER BY i.position, i.id""", (crate_id,)).fetchall()
        out = dict(crate)
        out["items"] = [dict(r) for r in items]
        return out
    finally:
        conn.close()


def update_crate(crate_id: int, *, name: Optional[str] = None,
                 note: Optional[str] = None, db_path: Path = DB_PATH) -> bool:
    """Rename a crate and/or change its note. False if it does not exist."""
    sets, params = [], []
    if name is not None:
        clean = name.strip()
        if not clean:
            raise ValueError("crate name cannot be empty")
        sets.append("name=?")
        params.append(clean)
    if note is not None:
        sets.append("note=?")
        params.append(note.strip())
    if not sets:
        return True
    sets.append("updated_at=datetime('now')")
    params.append(crate_id)
    conn = get_conn(db_path)
    try:
        cur = conn.execute(f"UPDATE crates SET {', '.join(sets)} WHERE id=?", params)
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_crate(crate_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a crate and its items. No FK cascade is declared anywhere in this
    schema, so children go explicitly — same as delete_song."""
    conn = get_conn(db_path)
    try:
        conn.execute("DELETE FROM crate_items WHERE crate_id=?", (crate_id,))
        cur = conn.execute("DELETE FROM crates WHERE id=?", (crate_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def add_crate_items(crate_id: int, rows: Iterable[Dict],
                    db_path: Path = DB_PATH) -> Dict:
    """Append rows to a crate, skipping ones already in it.

    `rows` are canonical ingest rows — the shape ingest.soundcloud._normalise and
    soundcloud_browse.track_row both produce. Callers pass already-normalised
    source_urls; UNIQUE(crate_id, source_url) does the deduping, so re-adding a
    page of search results is harmless.

    Returns {"added", "skipped", "item_ids"} so the UI can say "3 added, 2 already
    in this crate" rather than appearing to do nothing."""
    conn = get_conn(db_path)
    try:
        if not conn.execute("SELECT 1 FROM crates WHERE id=?", (crate_id,)).fetchone():
            raise ValueError(f"crate {crate_id} does not exist")

        start = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS n FROM crate_items WHERE crate_id=?",
            (crate_id,)).fetchone()["n"]

        added, skipped, item_ids = 0, 0, []
        seen: set = set()   # dedup within this request too, not only against the DB
        for row in rows:
            url = (row.get("source_url") or "").strip()
            if not url or url in seen:
                skipped += 1
                continue
            seen.add(url)
            # Link straight to the library when we already have it, so a freshly
            # added item shows its pipeline status without waiting for a relink.
            existing = conn.execute(
                "SELECT id FROM songs WHERE source_url=?", (url,)).fetchone()
            cur = conn.execute(
                """INSERT INTO crate_items
                       (crate_id, position, source_url, track_id, song_id,
                        payload_json, title, artist, duration_secs, thumbnail)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(crate_id, source_url) DO NOTHING""",
                (crate_id, start + added, url, str(row.get("track_id") or ""),
                 existing["id"] if existing else None,
                 json.dumps(row, ensure_ascii=False),
                 row.get("title") or "", row.get("artist") or "",
                 float(row.get("duration_secs") or 0.0), row.get("thumbnail") or ""))
            if cur.rowcount:
                added += 1
                item_ids.append(cur.lastrowid)
            else:
                skipped += 1
        conn.execute("UPDATE crates SET updated_at=datetime('now') WHERE id=?", (crate_id,))
        conn.commit()
        return {"added": added, "skipped": skipped, "item_ids": item_ids}
    finally:
        conn.close()


def remove_crate_items(crate_id: int, item_ids: Sequence[int],
                       db_path: Path = DB_PATH) -> int:
    """Remove items and close the gaps their positions leave behind, so position
    stays dense and a later reorder has a contiguous range to work with."""
    ids = [int(i) for i in item_ids]
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            f"DELETE FROM crate_items WHERE crate_id=? AND id IN ({placeholders})",
            [crate_id, *ids])
        removed = cur.rowcount
        remaining = conn.execute(
            "SELECT id FROM crate_items WHERE crate_id=? ORDER BY position, id",
            (crate_id,)).fetchall()
        for pos, row in enumerate(remaining):
            conn.execute("UPDATE crate_items SET position=? WHERE id=?", (pos, row["id"]))
        conn.execute("UPDATE crates SET updated_at=datetime('now') WHERE id=?", (crate_id,))
        conn.commit()
        return removed
    finally:
        conn.close()


def reorder_crate(crate_id: int, item_ids: Sequence[int],
                  db_path: Path = DB_PATH) -> bool:
    """Rewrite positions to the given order. The id set must be exactly the
    crate's items, each once — a partial list would silently drop tracks."""
    ids = [int(i) for i in item_ids]
    conn = get_conn(db_path)
    try:
        current = {r["id"] for r in conn.execute(
            "SELECT id FROM crate_items WHERE crate_id=?", (crate_id,)).fetchall()}
        if set(ids) != current or len(ids) != len(current):
            raise ValueError("item_ids must be exactly the crate's items, each once")
        # Two-pass, parking in a non-colliding range first. crate_items has no
        # UNIQUE on position today, but the mixes reorder does it this way and a
        # future index on (crate_id, position) would otherwise break this.
        for iid in ids:
            conn.execute("UPDATE crate_items SET position = position + 100000 WHERE id=?", (iid,))
        for pos, iid in enumerate(ids):
            conn.execute("UPDATE crate_items SET position=? WHERE id=?", (pos, iid))
        conn.execute("UPDATE crates SET updated_at=datetime('now') WHERE id=?", (crate_id,))
        conn.commit()
        return True
    finally:
        conn.close()


def relink_crate_songs(crate_id: Optional[int] = None, db_path: Path = DB_PATH,
                       conn: Optional[sqlite3.Connection] = None) -> int:
    """Point crate items at library songs that now exist, matching on source_url.
    Returns how many items gained a song_id.

    ``crate_id=None`` relinks every crate, which is what the shared ingest path
    runs: a track imported from the Library paste bar can be the same record a
    crate has been holding for a week, and that crate only becomes a library
    group once the item knows its song.

    `conn` joins the caller's transaction: the update runs on it, nothing is
    committed and it is left open."""
    own = conn is None
    if own:
        conn = get_conn(db_path)
    try:
        cur = conn.execute(
            """UPDATE crate_items
                  SET song_id = (SELECT s.id FROM songs s
                                  WHERE s.source_url = crate_items.source_url)
                WHERE (? IS NULL OR crate_id = ?)
                  AND song_id IS NULL
                  AND EXISTS (SELECT 1 FROM songs s
                               WHERE s.source_url = crate_items.source_url)""",
            (crate_id, crate_id))
        if own:
            conn.commit()
        return cur.rowcount
    finally:
        if own:
            conn.close()


def crate_payloads(crate_id: int, only_unlinked: bool = True,
                   db_path: Path = DB_PATH) -> List[Dict]:
    """The canonical ingest rows for a crate, in order.

    `only_unlinked` skips items already pointing at a library song, which is what
    "Ingest this crate" wants — the ingest path would report them as skipped
    duplicates anyway, but not asking is cheaper and makes the count honest."""
    conn = get_conn(db_path)
    sql = ("SELECT payload_json, source_url, title, artist FROM crate_items "
           "WHERE crate_id=?" + (" AND song_id IS NULL" if only_unlinked else "") +
           " ORDER BY position, id")
    rows = conn.execute(sql, (crate_id,)).fetchall()
    conn.close()
    out = []
    for r in rows:
        try:
            payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
        except (ValueError, TypeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        # A row written before payload_json existed, or one whose JSON is corrupt,
        # still has enough on the item itself to be ingestable.
        payload.setdefault("source_url", r["source_url"])
        payload.setdefault("title", r["title"] or "")
        payload.setdefault("artist", r["artist"] or "")
        out.append(payload)
    return out


# ── Crates as library groups ─────────────────────────────────────────────────
# The same table, asked the other question. Discover asks "which crates hold
# this SoundCloud URL" (crate_membership, keyed on the permalink, because the
# track may not be in the library at all). The Library asks "which of MY songs
# are in this group", keyed on song_id, and gets the answer for every group at
# once because the rail draws all their counts on first paint.


def library_groups(db_path: Path = DB_PATH) -> List[Dict]:
    """Every crate with the library songs it holds, in crate order.

    Two queries for the whole screen rather than one per crate. ``song_ids`` is
    ordered by the crate's own positions, so a saved SoundCloud playlist keeps
    its running order when the library is sorted by "group order".

    The join against songs is a second guard on top of delete_song clearing
    song_id: a group must never report a track the library no longer has, or its
    count disagrees with the rows it filters to.
    """
    conn = get_conn(db_path)
    try:
        crates = conn.execute(
            """SELECT c.id, c.name, c.note, c.updated_at, c.created_at,
                      COUNT(i.id)                             AS item_count,
                      COALESCE(SUM(i.song_id IS NOT NULL), 0) AS ingested_count
                 FROM crates c
                 LEFT JOIN crate_items i ON i.crate_id = c.id
                GROUP BY c.id
                ORDER BY c.name COLLATE NOCASE, c.id""").fetchall()
        linked = conn.execute(
            """SELECT i.crate_id AS crate_id, i.song_id AS song_id
                 FROM crate_items i
                 JOIN songs s ON s.id = i.song_id
                WHERE i.song_id IS NOT NULL
                ORDER BY i.crate_id, i.position, i.id""").fetchall()
    finally:
        conn.close()

    by_crate: Dict[int, List[int]] = {}
    for row in linked:
        by_crate.setdefault(row["crate_id"], []).append(row["song_id"])
    return [dict(c, song_ids=by_crate.get(c["id"], [])) for c in crates]


# A library song that was never imported from a link (or whose URL was lost) has
# no permalink to key a crate item on, and '' would collide across every such
# song under UNIQUE(crate_id, source_url) -- silently making them one item. The
# sentinel is deliberately not a URL: nothing may ever try to fetch it, and the
# URL export filters it out for the same reason.
LOCAL_SONG_URL = "local:song/{id}"


def add_songs_to_crate(crate_id: int, song_ids: Sequence[int],
                       db_path: Path = DB_PATH) -> Dict:
    """Put library songs into a crate — the Library's counterpart to Discover's
    "add these browse rows to a crate".

    The item is written already linked (song_id set) rather than waiting for a
    relink: the track is in the library by definition, so there is nothing left
    to ingest and ``crate_payloads(only_unlinked=True)`` correctly skips it.

    Returns {"added", "skipped", "item_ids"}, the same shape add_crate_items
    returns, so the UI says "3 added, 2 already in this group"."""
    ids = [int(s) for s in song_ids]
    if not ids:
        return {"added": 0, "skipped": 0, "item_ids": []}

    conn = get_conn(db_path)
    try:
        if not conn.execute("SELECT 1 FROM crates WHERE id=?", (crate_id,)).fetchone():
            raise ValueError(f"crate {crate_id} does not exist")

        start = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS n FROM crate_items WHERE crate_id=?",
            (crate_id,)).fetchone()["n"]

        added, skipped, item_ids = 0, 0, []
        seen: set = set()
        for song_id in ids:
            if song_id in seen:
                skipped += 1
                continue
            seen.add(song_id)
            song = conn.execute("SELECT * FROM songs WHERE id=?", (song_id,)).fetchone()
            if song is None:
                skipped += 1
                continue
            row = dict(song)
            url = (row.get("source_url") or "").strip() or LOCAL_SONG_URL.format(id=song_id)
            # An item already pointing at this song is a duplicate even when its
            # URL differs (the same record re-imported under a tidied permalink).
            dupe = conn.execute(
                "SELECT 1 FROM crate_items WHERE crate_id=? AND song_id=?",
                (crate_id, song_id)).fetchone()
            if dupe:
                skipped += 1
                continue
            payload = {k: row.get(k) for k in (
                "title", "artist", "genre", "artist_id", "track_id", "duration_str",
                "upload_date", "likes", "reposts", "comments", "plays", "thumbnail",
                "tags", "release_year", "duration_secs")}
            payload["source_url"] = url
            cur = conn.execute(
                """INSERT INTO crate_items
                       (crate_id, position, source_url, track_id, song_id,
                        payload_json, title, artist, duration_secs, thumbnail)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(crate_id, source_url) DO NOTHING""",
                (crate_id, start + added, url, str(row.get("track_id") or ""), song_id,
                 json.dumps(payload, ensure_ascii=False),
                 row.get("title") or "", row.get("artist") or "",
                 float(row.get("duration_secs") or 0.0), row.get("thumbnail") or ""))
            if cur.rowcount:
                added += 1
                item_ids.append(cur.lastrowid)
            else:
                skipped += 1
        conn.execute("UPDATE crates SET updated_at=datetime('now') WHERE id=?", (crate_id,))
        conn.commit()
        return {"added": added, "skipped": skipped, "item_ids": item_ids}
    finally:
        conn.close()


def remove_songs_from_crate(crate_id: int, song_ids: Sequence[int],
                            db_path: Path = DB_PATH) -> int:
    """Take library songs out of a group. Returns how many items went.

    Resolves to item ids and hands them to remove_crate_items so the positions
    are re-densed by the one function that knows how."""
    ids = [int(s) for s in song_ids]
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            f"SELECT id FROM crate_items WHERE crate_id=? AND song_id IN ({placeholders})",
            [crate_id, *ids]).fetchall()
    finally:
        conn.close()
    return remove_crate_items(crate_id, [r["id"] for r in rows], db_path=db_path)


# ── Analysis timings ──────────────────────────────────────────────────────────

def record_analysis_run(grp: str, ms: float, song_id: Optional[int] = None,
                        stem_type: Optional[str] = None, ok: bool = True,
                        error: Optional[str] = None,
                        audio_secs: Optional[float] = None,
                        analyzer: Optional[str] = None,
                        tier: Optional[int] = None,
                        content_hash: Optional[str] = None,
                        peak_mb: Optional[float] = None,
                        db_path: Optional[Path] = None) -> None:
    """Append one timing row. Never raises: timings are diagnostics, and a
    locked or missing database must not fail the stage being timed.
    ``peak_mb`` — the process's resident-memory peak during the unit, where it
    was measured (allin1)."""
    try:
        conn = get_conn(db_path) if db_path else get_conn()
        try:
            conn.execute(
                """INSERT INTO analysis_runs
                   (song_id, stem_type, grp, tier, analyzer, ms, audio_secs, ok,
                    error, content_hash, peak_mb)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (song_id, stem_type, grp, tier, analyzer, float(ms),
                 audio_secs, 1 if ok else 0,
                 (error or None) and str(error)[:500], content_hash, peak_mb))
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).warning(
            "could not record analysis timing %s for song %s", grp, song_id,
            exc_info=True)


def get_feature_cache(content_hash: str, grp: str,
                      db_path: Optional[Path] = None) -> Optional[Dict]:
    """The stored row for one (content, group), or None. The caller decides
    whether its version and params still match (analysis/cache.py)."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        row = conn.execute(
            """SELECT content_hash, grp, version, params_hash, analyzer,
                      payload_json, arrays_path, ms, computed_at
                 FROM feature_cache WHERE content_hash=? AND grp=?""",
            (content_hash, grp)).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


def put_feature_cache(content_hash: str, grp: str, version: int,
                      params_hash: str, payload_json: str,
                      analyzer: Optional[str] = None,
                      arrays_path: Optional[str] = None,
                      ms: Optional[float] = None,
                      db_path: Optional[Path] = None) -> None:
    """Store (replace) one group's result for one content hash."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        conn.execute(
            """INSERT INTO feature_cache
                   (content_hash, grp, version, params_hash, analyzer,
                    payload_json, arrays_path, ms, computed_at)
               VALUES (?,?,?,?,?,?,?,?, datetime('now'))
               ON CONFLICT(content_hash, grp) DO UPDATE SET
                   version=excluded.version, params_hash=excluded.params_hash,
                   analyzer=excluded.analyzer, payload_json=excluded.payload_json,
                   arrays_path=excluded.arrays_path, ms=excluded.ms,
                   computed_at=excluded.computed_at""",
            (content_hash, grp, int(version), params_hash, analyzer,
             payload_json, arrays_path, ms))
        conn.commit()
    finally:
        conn.close()


def feature_cache_summary(db_path: Optional[Path] = None) -> List[Dict]:
    """Rows and total compute-ms stored per (group, version)."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        rows = conn.execute(
            """SELECT grp, version, COUNT(*) AS rows, COALESCE(SUM(ms), 0) AS ms
                 FROM feature_cache GROUP BY grp, version ORDER BY grp, version"""
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def feature_cache_for_stems(grps: Sequence[str], stem_type: Optional[str] = None,
                            db_path: Optional[Path] = None) -> List[Dict]:
    """Cached group rows joined to the stems whose current bytes they describe:
    song_id, stem_type, content_hash, grp, version, params_hash, payload_json.
    A cache row for bytes no stem points at any more is not returned."""
    if not grps:
        return []
    marks = ",".join("?" * len(grps))
    sql = (f"""SELECT st.song_id, st.stem_type, fc.content_hash, fc.grp,
                      fc.version, fc.params_hash, fc.payload_json
                 FROM stems st JOIN feature_cache fc
                   ON fc.content_hash = st.content_hash
                WHERE fc.grp IN ({marks})""")
    args: list = list(grps)
    if stem_type:
        sql += " AND st.stem_type = ?"
        args.append(stem_type)
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def analysed_stem_count(db_path: Optional[Path] = None) -> Dict[str, int]:
    """Stems that have been hashed by an analysis, per stem type."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        rows = conn.execute(
            """SELECT stem_type, COUNT(*) AS n FROM stems
                WHERE content_hash IS NOT NULL GROUP BY stem_type""").fetchall()
    finally:
        conn.close()
    return {r["stem_type"]: r["n"] for r in rows}


def set_stem_content_hash(song_id: int, stem_type: str, content_hash: str,
                          db_path: Optional[Path] = None) -> None:
    """Record which bytes a stems row points at (never fails the caller)."""
    try:
        conn = get_conn(db_path) if db_path else get_conn()
        try:
            conn.execute("UPDATE stems SET content_hash=? WHERE song_id=? AND stem_type=?",
                         (content_hash, song_id, stem_type))
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).warning(
            "could not record content hash for song %s/%s", song_id, stem_type,
            exc_info=True)


def analysis_timing_summary(since: Optional[str] = None,
                            db_path: Optional[Path] = None) -> List[Dict]:
    """Per (grp, stem_type): run count, failures, median/p90/total ms and the
    median real-time factor. Medians are computed here rather than in SQL
    because SQLite has no percentile function."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        sql = "SELECT grp, stem_type, ms, audio_secs, ok FROM analysis_runs"
        args: list = []
        if since:
            sql += " WHERE at >= ?"
            args.append(since)
        rows = conn.execute(sql, args).fetchall()
    finally:
        conn.close()

    def _pct(values: list, q: float) -> Optional[float]:
        if not values:
            return None
        values = sorted(values)
        idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        return values[idx]

    groups: Dict[tuple, Dict] = {}
    for r in rows:
        key = (r["grp"], r["stem_type"])
        g = groups.setdefault(key, {"ms": [], "rtf": [], "failed": 0})
        if not r["ok"]:
            g["failed"] += 1
            continue
        g["ms"].append(r["ms"])
        if r["audio_secs"]:
            g["rtf"].append(r["ms"] / 1000.0 / r["audio_secs"])

    out = []
    for (grp, stem), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        rtf = _pct(g["rtf"], 0.5)
        med, p90 = _pct(g["ms"], 0.5), _pct(g["ms"], 0.9)
        out.append({
            "grp": grp, "stem_type": stem, "runs": len(g["ms"]),
            "failed": g["failed"],
            "median_ms": round(med, 1) if med is not None else None,
            "p90_ms": round(p90, 1) if p90 is not None else None,
            "total_ms": round(sum(g["ms"]), 1),
            "median_rtf": round(rtf, 4) if rtf is not None else None,
        })
    return out


# ── Embeddings ───────────────────────────────────────────────────────────────

EMBEDDING_KIND = "effnet"
_EMBEDDING_GROUP = "essentia.effnet"


def pack_vector(values) -> bytes:
    """float32 bytes for an embeddings.vector BLOB."""
    from array import array
    return array("f", [float(v) for v in values]).tobytes()


def unpack_vector(blob: bytes) -> List[float]:
    from array import array
    out = array("f")
    out.frombytes(blob)
    return out.tolist()


def sync_embeddings(song_ids: Optional[Sequence[int]] = None,
                    db_path: Optional[Path] = None) -> Dict[str, int]:
    """Copy the EffNet mean embedding of each full mix from feature_cache into
    `embeddings`, for songs that have none or whose audio changed since — no
    re-analysis, nothing decoded. Rows describing bytes the song no longer has
    are dropped first. `song_ids` limits it to those songs (the analysis stage
    passes its one track); None is the whole library (the backfill job).

    One connection, read then write: nothing else is called while it is open.
    Returns {"written", "removed"}."""
    ids = None if song_ids is None else sorted({int(i) for i in song_ids})
    if ids is not None and not ids:
        return {"written": 0, "removed": 0}
    scope = "" if ids is None else f" AND st.song_id IN ({','.join('?' * len(ids))})"
    escope = "" if ids is None else f" AND song_id IN ({','.join('?' * len(ids))})"
    args = [] if ids is None else list(ids)
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        removed = conn.execute(
            f"""DELETE FROM embeddings
                 WHERE kind = ?{escope}
                   AND NOT EXISTS (SELECT 1 FROM stems st
                                    WHERE st.song_id = embeddings.song_id
                                      AND st.stem_type = 'full'
                                      AND st.content_hash = embeddings.content_hash)""",
            [EMBEDDING_KIND, *args]).rowcount
        rows = conn.execute(
            f"""SELECT st.song_id, fc.content_hash, fc.payload_json
                  FROM stems st
                  JOIN feature_cache fc ON fc.content_hash = st.content_hash
                                       AND fc.grp = ?
                  LEFT JOIN embeddings e ON e.song_id = st.song_id AND e.kind = ?
                 WHERE st.stem_type = 'full' AND e.song_id IS NULL{scope}""",
            [_EMBEDDING_GROUP, EMBEDDING_KIND, *args]).fetchall()
        new = []
        for r in rows:
            try:
                vec = (json.loads(r["payload_json"]) or {}).get("embedding_mean")
                blob = pack_vector(vec) if vec else None
            except (TypeError, ValueError):
                blob = None
            if blob:
                new.append((r["song_id"], EMBEDDING_KIND, len(vec), blob, r["content_hash"]))
        conn.executemany(
            """INSERT INTO embeddings (song_id, kind, dim, vector, content_hash, updated_at)
               VALUES (?,?,?,?,?, datetime('now'))
               ON CONFLICT(song_id, kind) DO UPDATE SET
                   dim=excluded.dim, vector=excluded.vector,
                   content_hash=excluded.content_hash, updated_at=excluded.updated_at""",
            new)
        conn.commit()
    finally:
        conn.close()
    return {"written": len(new), "removed": int(removed or 0)}


def embeddings_coverage(db_path: Optional[Path] = None) -> Dict:
    """How many analysed tracks have an embedding: {"with", "total",
    "coverage"} — coverage is with/total, None for an empty library."""
    conn = get_conn(db_path) if db_path else get_conn()
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM songs WHERE status='analysed'").fetchone()[0]
        have = conn.execute(
            """SELECT COUNT(*) FROM embeddings e JOIN songs s ON s.id = e.song_id
                WHERE e.kind = ? AND s.status = 'analysed'""",
            (EMBEDDING_KIND,)).fetchone()[0]
    finally:
        conn.close()
    return {"with": int(have), "total": int(total),
            "coverage": round(have / total, 4) if total else None}


# ── Pair lookup by its four ids ──────────────────────────────────────────────

def partner_ranks(song_id: int, side: str = "vocal",
                  combo_type: str = "vocal_over_instrumental",
                  db_path: Path = DB_PATH) -> tuple[Dict[int, int], int]:
    """Where each partner of one track ranks among all of its partners, by the
    best score of any section pairing — ({partner_song_id: rank}, how many).

    The dock's headline when it is scoped to a track: "#3 of 20 beds" says
    which bed is best for THIS vocal, where the library percentile reads 99 or
    100 for every row of a good track's list. Hidden pairs and excluded tracks
    are left out, as the listing leaves them out. `side` is the scoped track's
    role: "vocal" ranks its beds, "instrumental" its vocals."""
    me, other = (("vocal_song_id", "inst_song_id") if side == "vocal"
                 else ("inst_song_id", "vocal_song_id"))
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            f"""SELECT mc.{other} AS partner, MAX(mc.score_total) AS best
                FROM mashup_candidates mc
                WHERE mc.{me} = ? AND mc.combo_type = ?
                  AND NOT EXISTS (SELECT 1 FROM pair_hidden h
                                  WHERE h.vocal_song_id = mc.vocal_song_id
                                    AND h.inst_song_id = mc.inst_song_id)
                  AND NOT EXISTS (SELECT 1 FROM track_excluded x
                                  WHERE x.song_id IN (mc.vocal_song_id, mc.inst_song_id))
                GROUP BY mc.{other}
                ORDER BY best DESC, partner""",
            (song_id, combo_type)).fetchall()
    finally:
        conn.close()
    return {r["partner"]: i + 1 for i, r in enumerate(rows)}, len(rows)


def candidates_for_pairs(keys: Sequence[Tuple[int, int, Optional[int], Optional[int]]],
                         db_path: Path = DB_PATH) -> Dict[tuple, Optional[Dict]]:
    """candidate_for_pair for many pairs in ONE enriched query, keyed by the
    four ids asked for. A set used to make one listing query per item — 19 ms
    each, 1.4 s for 72 items (the 2026-10-10 profile) — on every load and add.

    With sections, that section pairing; without (both None), the pair's best
    row. None for a pair with no scored row (a gate, or no re-score yet)."""
    keys = list(keys)
    if not keys:
        return {}
    song_pairs = {(k[0], k[1]) for k in keys}
    rows = get_candidates_enriched(
        combo_type="vocal_over_instrumental", pairs=song_pairs,
        max_per_song=0, max_per_song_pair=0,
        limit=min(200 * len(song_pairs), 50000), include_hidden=True,
        db_path=db_path)
    best: Dict[tuple, Dict] = {}
    exact: Dict[tuple, Dict] = {}
    for r in rows:   # ranked best first, so the first row per pair is its best
        sp = (r["vocal_song_id"], r["inst_song_id"])
        best.setdefault(sp, r)
        exact.setdefault(sp + (r.get("vocal_section_idx"), r.get("inst_section_idx")), r)
    out: Dict[tuple, Optional[Dict]] = {}
    for k in keys:
        v, i, vs, ins = k
        out[k] = best.get((v, i)) if vs is None and ins is None else exact.get((v, i, vs, ins))
    return out


def candidate_for_pair(vocal_song_id: int, inst_song_id: int,
                       vocal_section: Optional[int] = None,
                       inst_section: Optional[int] = None,
                       db_path: Path = DB_PATH) -> Optional[Dict]:
    """The scored vocal-over-bed row for one pair, enriched exactly as the dock
    lists it. With sections, that section pairing; without, the pair's best.
    None when the pair is not scored (it failed a gate, or no re-score yet)."""
    key = (vocal_song_id, inst_song_id, vocal_section, inst_section)
    return candidates_for_pairs([key], db_path=db_path)[key]


def _pair_where(vocal_song_id, inst_song_id, vocal_section, inst_section):
    return ("vocal_song_id=? AND inst_song_id=? AND COALESCE(vocal_section,-1)=? "
            "AND COALESCE(inst_section,-1)=?",
            (vocal_song_id, inst_song_id,
             -1 if vocal_section is None else vocal_section,
             -1 if inst_section is None else inst_section))


# ── Pair notes ───────────────────────────────────────────────────────────────

def set_pair_note(vocal_song_id: int, inst_song_id: int,
                  vocal_section: Optional[int], inst_section: Optional[int],
                  note: str, db_path: Path = DB_PATH) -> None:
    """Write (or, with an empty note, delete) the note on one pair."""
    where, args = _pair_where(vocal_song_id, inst_song_id, vocal_section, inst_section)
    conn = get_conn(db_path)
    try:
        conn.execute(f"DELETE FROM pair_notes WHERE {where}", args)
        if (note or "").strip():
            conn.execute(
                "INSERT INTO pair_notes(vocal_song_id, inst_song_id, vocal_section,"
                " inst_section, note, engine) VALUES (?,?,?,?,?,?)",
                (vocal_song_id, inst_song_id, vocal_section, inst_section,
                 note.strip(),
                 section_namespace(vocal_section) if vocal_section is not None
                 else _engine(None)))
        conn.commit()
    finally:
        conn.close()


def get_pair_notes(db_path: Path = DB_PATH) -> List[Dict]:
    conn = get_conn(db_path)
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM pair_notes ORDER BY updated_at DESC").fetchall()]
    finally:
        conn.close()


# ── Section lines ────────────────────────────────────────────────────────────

def set_section_line(song_id: int, start_sec: float, end_sec: float, text: str,
                     db_path: Path = DB_PATH) -> None:
    """Write (or, with empty text, clear) the line of the section spanning
    [start_sec, end_sec): any line anchored inside it is replaced by one
    anchored at its midpoint."""
    conn = get_conn(db_path)
    try:
        conn.execute("DELETE FROM section_lines WHERE song_id=? AND anchor_sec>=? AND anchor_sec<?",
                     (song_id, start_sec, end_sec))
        if (text or "").strip():
            conn.execute("INSERT INTO section_lines(song_id, anchor_sec, text) VALUES (?,?,?)",
                         (song_id, round((start_sec + end_sec) / 2.0, 3), text.strip()))
        conn.commit()
    finally:
        conn.close()


def section_lines_for(song_id: int, sections: List[Dict],
                      db_path: Path = DB_PATH) -> List[Optional[str]]:
    """Each section's line: the first one anchored inside it, else None."""
    conn = get_conn(db_path)
    try:
        lines = conn.execute("SELECT anchor_sec, text FROM section_lines WHERE song_id=? "
                             "ORDER BY anchor_sec", (song_id,)).fetchall()
    finally:
        conn.close()
    out = []
    for s in sections:
        hit = next((r["text"] for r in lines
                    if s["start_sec"] <= r["anchor_sec"] < s["end_sec"]), None)
        out.append(hit)
    return out


# ── Segments (the section-level playground) ──────────────────────────────────

SEGMENT_ROLES = ("vocal", "bed")


# The section columns list_segments reads, for the allin1 engine's union of the
# two tables (a track allin1 has not cut keeps its Essentia sections).
_SEGMENT_SECTION_COLS = (
    "song_id", "section_index", "label", "start_sec", "end_sec", "energy",
    "energy_absolute", "energy_trend", "vocal_presence", "vocal_activity",
    "section_class", "bar_count", "phrase_length_bars", "bpm", "bpm_source",
    "camelot", "f0_json", "confidence", "provisional")


def _segment_source(engine: Optional[str]) -> str:
    if _engine(engine) != "allin1":
        return "sections"
    cols = ", ".join(_SEGMENT_SECTION_COLS)
    a1 = ("SELECT a.id + %d AS id, %s FROM sections_allin1 a JOIN songs sp "
          "ON sp.id = a.song_id WHERE a.pipeline = COALESCE(sp.separation_pipeline, "
          "'unified_4stem')") % (ALLIN1_SEGMENT_ID_BASE,
                                ", ".join(f"a.{c}" for c in _SEGMENT_SECTION_COLS))
    return (f"(SELECT id, {cols} FROM sections WHERE song_id NOT IN "
            f"(SELECT song_id FROM ({a1})) UNION ALL {a1})")


def list_segments(role: str, db_path: Path = DB_PATH,
                  engine: Optional[str] = None) -> List[Dict]:
    """Every section worth offering on one side of a mashup, one row each —
    the Segments screen's two tables (GET /api/segments).

    `vocal`: sections of tracks with an analysed vocal stem whose vocal level
    clears the scorer's own floor (matcher.plan.VOCAL_PRESENCE_MIN; unmeasured
    passes, as it does there). `bed`: sections of tracks with an analysed
    instrumental stem. Provisional (quick-tier) sections and excluded tracks
    are left out on both sides — the matcher never pairs them either.

    Tempo and key are the full mix's (matcher.match._with_full_bpm: a stem's
    own estimate is the least reliable number in the table); the section's own
    tempo and key ride beside them. Heavy columns (chroma, beat grids) are not
    returned: the list is unpaginated and filtered in the browser. NULL is
    unmeasured, never zero. One connection, four queries."""
    from matcher.compat import top_style
    from matcher.plan import VOCAL_PRESENCE_MIN
    if role not in SEGMENT_ROLES:
        raise ValueError(f"role must be one of {SEGMENT_ROLES}")
    stem = "vocals" if role == "vocal" else "instrumental"
    side_col = "vocal" if role == "vocal" else "inst"
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            f"""SELECT x.id AS segment_id, x.song_id, x.section_index, x.label,
                       x.start_sec, x.end_sec, x.energy, x.energy_absolute,
                       x.energy_trend, x.vocal_presence, x.vocal_activity,
                       x.section_class, x.bar_count, x.phrase_length_bars,
                       x.bpm AS section_bpm, x.bpm_source,
                       x.camelot AS section_camelot, x.f0_json, x.confidence,
                       s.title, s.artist, s.genre, s.release_year, s.duration_secs,
                       s.thumbnail,
                       ff.bpm, ff.bpm_confidence, ff.camelot, ff.key, ff.mode,
                       ff.key_confidence, ff.tags_json, ff.lufs,
                       sf.residual_vocal_ratio, st.quality AS stem_quality
                FROM {_segment_source(engine)} x
                JOIN songs s ON s.id = x.song_id
                JOIN features sf ON sf.song_id = x.song_id AND sf.stem_type = ?
                LEFT JOIN features ff ON ff.song_id = x.song_id AND ff.stem_type = 'full'
                LEFT JOIN stems st ON st.song_id = x.song_id AND st.stem_type = ?
                WHERE COALESCE(x.provisional, 0) = 0
                  AND NOT EXISTS (SELECT 1 FROM track_excluded te
                                  WHERE te.song_id = x.song_id)
                  {"AND (x.vocal_presence IS NULL OR x.vocal_presence >= ?)"
                   if role == "vocal" else ""}
                ORDER BY s.id, x.section_index""",
            (stem, stem, VOCAL_PRESENCE_MIN) if role == "vocal" else (stem, stem),
        ).fetchall()
        lines = conn.execute(
            "SELECT song_id, anchor_sec, text FROM section_lines "
            "ORDER BY song_id, anchor_sec").fetchall()
        uses = conn.execute(
            f"""SELECT {side_col}_song_id AS song_id, {side_col}_section_idx AS idx,
                       COUNT(*) AS n
                FROM mashup_candidates
                WHERE combo_type = 'vocal_over_instrumental'
                  AND {side_col}_section_idx IS NOT NULL
                GROUP BY {side_col}_song_id, {side_col}_section_idx""").fetchall()
    finally:
        conn.close()

    lines_by_song: Dict[int, list] = {}
    for r in lines:
        lines_by_song.setdefault(r["song_id"], []).append((r["anchor_sec"], r["text"]))
    use_count = {(r["song_id"], r["idx"]): r["n"] for r in uses}
    # The section's absolute energy as a rank among this side's sections: the
    # stored `energy` is relative to its own record, which cannot compare two.
    ranked = sorted((r["energy_absolute"], r["segment_id"]) for r in rows
                    if r["energy_absolute"] is not None)
    n = len(ranked)
    energy_rank = {sid: (k / (n - 1) if n > 1 else 0.5)
                   for k, (_, sid) in enumerate(ranked)}

    out = []
    style: Dict[int, Optional[str]] = {}     # one tags_json parse per song
    for r in rows:
        d = dict(r)
        f0 = json.loads(d.pop("f0_json")) if d.get("f0_json") else None
        d["sung_low"] = f0.get("p10_midi") if f0 else None
        d["sung_high"] = f0.get("p90_midi") if f0 else None
        d["sung_median"] = f0.get("median_midi") if f0 else None
        tags = d.pop("tags_json")
        if d["song_id"] not in style:
            style[d["song_id"]] = top_style(tags)
        d["style"] = style[d["song_id"]]
        d["role"] = role
        d["duration"] = round(float(d["end_sec"]) - float(d["start_sec"]), 3)
        rank = energy_rank.get(d["segment_id"])
        d["energy_rank"] = round(rank, 4) if rank is not None else None
        d["usable"] = (d.get("label") or "verse") not in ("intro", "outro")
        d["uses"] = use_count.get((d["song_id"], d["section_index"]), 0)
        d["line"] = next((t for a, t in lines_by_song.get(d["song_id"], ())
                          if d["start_sec"] <= a < d["end_sec"]), None)
        out.append(d)
    return out


def get_segment(segment_id: int, db_path: Path = DB_PATH) -> Optional[Dict]:
    """One section by its row id, decoded like get_sections, or None. An id
    from ALLIN1_SEGMENT_ID_BASE up names an allin1 section."""
    a1 = int(segment_id) >= ALLIN1_SEGMENT_ID_BASE
    conn = get_conn(db_path)
    try:
        r = conn.execute(
            "SELECT song_id, section_index FROM sections_allin1 WHERE id=?"
            if a1 else "SELECT song_id, section_index FROM sections WHERE id=?",
            (int(segment_id) - (ALLIN1_SEGMENT_ID_BASE if a1 else 0),)).fetchone()
    finally:
        conn.close()
    if r is None:
        return None
    return next((s for s in get_sections(r["song_id"], db_path=db_path,
                                         engine="allin1" if a1 else "essentia")
                 if s["section_index"] == r["section_index"]), None)


# ── Implicit pair events (readme §5.13) ───────────────────────────────────────

# What can be recorded about a pair, and where from. Both are stored as text
# and read by the learning loop, so a name is never renamed (the same rule as
# verdicts and reason keys, §7) — add a new one instead.
PAIR_EVENTS = ("shown", "loop_play", "skip", "expand", "open_studio", "render",
               "fl_export", "export", "hide", "compare", "rate")
PAIR_EVENT_CONTEXTS = ("dock", "track_detail", "studio", "parts", "mixes", "match")
# Raw rows older than this are folded into pair_event_summary…
PAIR_EVENT_RETENTION_DAYS = 180
# …and so is the oldest overflow past this many, whatever its age, so the raw
# table is bounded even for a library judged all day.
PAIR_EVENT_MAX_RAW = 500_000
PAIR_EVENT_MAX_BATCH = 500
_PAIR_EVENT_TEXT_MAX = 64


def _event_int(value, minimum: Optional[int] = None) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    if out != value and not (isinstance(value, str) and value.strip() == str(out)):
        return None                     # 3.7 is not a song id
    if minimum is not None and out < minimum:
        return None
    return out


def clean_pair_events(events) -> List[tuple]:
    """The rows worth storing from one client batch, as insert tuples. Anything
    malformed is dropped rather than raised: an event is never a reason for a
    request to fail (readme §5.13). At most PAIR_EVENT_MAX_BATCH are kept."""
    import math
    out: List[tuple] = []
    if not isinstance(events, (list, tuple)):
        return out
    for e in events:
        if len(out) >= PAIR_EVENT_MAX_BATCH:
            break
        if not isinstance(e, dict) or e.get("event") not in PAIR_EVENTS:
            continue
        vocal = _event_int(e.get("vocal_song_id"), 1)
        inst = _event_int(e.get("inst_song_id"), 1)
        if vocal is None or inst is None:
            continue
        value = e.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            value = None
        context = e.get("context")
        if context not in PAIR_EVENT_CONTEXTS:
            context = None
        version = e.get("scorer_version")
        version = (version.strip()[:_PAIR_EVENT_TEXT_MAX] or None
                   if isinstance(version, str) else None)
        out.append((vocal, inst, _event_int(e.get("vocal_section"), 0),
                    _event_int(e.get("inst_section"), 0), e["event"],
                    None if value is None else float(value), context, version,
                    _event_int(e.get("rank_shown"), 1)))
    return out


def insert_pair_events(rows: Sequence[tuple], db_path: Path = DB_PATH) -> int:
    """Append cleaned event rows (clean_pair_events): one connection, one
    statement, one commit."""
    if not rows:
        return 0
    conn = get_conn(db_path)
    try:
        conn.executemany(
            """INSERT INTO pair_events (vocal_song_id, inst_song_id, vocal_section,
                   inst_section, event, value, context, scorer_version, rank_shown)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def compact_pair_events(max_age_days: int = PAIR_EVENT_RETENTION_DAYS,
                        max_raw: int = PAIR_EVENT_MAX_RAW,
                        db_path: Path = DB_PATH) -> Dict:
    """Fold old raw events into pair_event_summary and delete them.

    Folded: everything older than `max_age_days`, plus the oldest rows beyond
    `max_raw`. A summary row is a pair + event + context with how many times it
    happened (`n`), how many of those were shown in the top five (`n_top5`,
    what the learning loop's "seen and ignored" signal needs), the summed
    `value` (seconds listened, stars) and the first and last time.
    `scorer_version` and the exact rank are not carried over.

    One transaction (models.connection): the summary's count must grow by
    exactly the number of rows about to be deleted, or nothing is deleted.
    """
    with connection(db_path) as conn:
        # The age cutoff is read once, so the count, the copy and the delete
        # below all mean the same rows even if the clock ticks between them.
        cutoff = conn.execute("SELECT datetime('now', ?)",
                              (f"-{int(max_age_days)} days",)).fetchone()[0]
        # Ids are monotonic (AUTOINCREMENT), so "the oldest beyond the cap" is
        # everything up to one id.
        over = conn.execute(
            "SELECT id FROM pair_events ORDER BY id DESC LIMIT 1 OFFSET ?",
            (max(0, int(max_raw)),)).fetchone()
        where, args = "(created_at < ? OR id <= ?)", (cutoff, over[0] if over else 0)
        doomed = conn.execute(
            f"SELECT COUNT(*) FROM pair_events WHERE {where}", args).fetchone()[0]
        if not doomed:
            return {"folded": 0, "raw": conn.execute(
                "SELECT COUNT(*) FROM pair_events").fetchone()[0]}
        before = conn.execute(
            "SELECT COALESCE(SUM(n), 0) FROM pair_event_summary").fetchone()[0]
        # The SELECT's WHERE is what lets SQLite parse ON CONFLICT after it.
        conn.execute(
            f"""INSERT INTO pair_event_summary (vocal_song_id, inst_song_id,
                   vocal_section, inst_section, event, context, n, n_top5,
                   value_sum, first_at, last_at)
               SELECT vocal_song_id, inst_song_id, vocal_section, inst_section,
                      event, context, COUNT(*),
                      SUM(CASE WHEN rank_shown BETWEEN 1 AND 5 THEN 1 ELSE 0 END),
                      COALESCE(SUM(value), 0), MIN(created_at), MAX(created_at)
                 FROM pair_events WHERE {where}
                GROUP BY vocal_song_id, inst_song_id, COALESCE(vocal_section, -1),
                         COALESCE(inst_section, -1), event, COALESCE(context, '')
               ON CONFLICT(vocal_song_id, inst_song_id, COALESCE(vocal_section, -1),
                           COALESCE(inst_section, -1), event, COALESCE(context, ''))
               DO UPDATE SET n = n + excluded.n,
                             n_top5 = n_top5 + excluded.n_top5,
                             value_sum = value_sum + excluded.value_sum,
                             first_at = MIN(COALESCE(first_at, excluded.first_at),
                                            excluded.first_at),
                             last_at = MAX(COALESCE(last_at, excluded.last_at),
                                           excluded.last_at)""", args)
        after = conn.execute(
            "SELECT COALESCE(SUM(n), 0) FROM pair_event_summary").fetchone()[0]
        if after - before != doomed:
            raise RuntimeError(
                f"pair_events compaction folded {after - before} of {doomed} rows; "
                "nothing was deleted")
        conn.execute(f"DELETE FROM pair_events WHERE {where}", args)
        raw = conn.execute("SELECT COUNT(*) FROM pair_events").fetchone()[0]
    return {"folded": int(doomed), "raw": int(raw)}


def pair_event_counts(db_path: Path = DB_PATH) -> Dict:
    """How many events are held, raw and folded, per event name."""
    conn = get_conn(db_path)
    try:
        raw = {r[0]: r[1] for r in conn.execute(
            "SELECT event, COUNT(*) FROM pair_events GROUP BY event")}
        folded = {r[0]: r[1] for r in conn.execute(
            "SELECT event, SUM(n) FROM pair_event_summary GROUP BY event")}
    finally:
        conn.close()
    return {"raw": raw, "summary": folded,
            "raw_total": sum(raw.values()), "summary_total": sum(folded.values())}
