"""matcher/original.py — a new bed against the one the vocal was written over
(readme §5.7, "The original match").

A vocal already has one bed it certainly works with: its own instrumental. So
the question "will this vocal sit on that bed?" is answered by comparing the
two BEDS, bar for bar, where the placement puts them: the same chords at the
same moments, the same bass, a level that rises and falls together and a like
tonal balance. It is a far sharper test than the vocal's notes against the new
bed's (a melody fits many chords; an instrumental is nearly a fingerprint of
one progression), and it answers two more questions on the way: how far to
transpose the bed, and which of its bars the vocal should land on.

What it reads is one row per bar of each song (`song_bars`): the
instrumental's chroma, the bass's chroma and the instrumental's level. The
rows are averaged from the per-frame sidecars the analysis already wrote
(analysis/timeseries.py) — no audio is decoded and nothing is re-analysed —
the first time a song is scored, and again only when its stems or its bar
lines change.
"""
from __future__ import annotations

import logging
import zlib
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from matcher.section_score import ORIGINAL_TYPICAL

log = logging.getLogger(__name__)

VERSION = 1
# The chords carry the comparison; the bass says which inversion and root.
W_CHORDS, W_BASS = 0.75, 0.25
# Two instrumentals' chroma are never near orthogonal: real music spans about
# this much of the cosine, so it is stretched over 0-1.
NOTES_FLOOR, NOTES_SPAN = 0.55, 0.40
# score_original: the notes lead; the balance and the level's shape follow.
BLEND = {"notes": 0.6, "balance": 0.2, "level": 0.2}
MIN_BARS = 4                 # fewer bars in the overlap say nothing
# What another landing bar must beat the first by: repeated phrases score alike
# on several bars, and the first is the arrangement's own. Only bars on the
# 8-bar phrase are offered (phrase_align.LANDING_BARS): letting the vocal land
# on any bar found no better partners and moved a third of all pairs off theirs.
LANDING_MARGIN = 0.02
_SCALE = np.sqrt(np.array([W_CHORDS, W_BASS], dtype=np.float32))[None, :, None]
# _DIAG[k] = the flat cells (c, j) of a 12 x 12 product with c - j = k (mod 12):
# summing them correlates the vocal's bed with the new one moved UP k semitones.
_C, _J = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
_DIAG = np.stack([np.flatnonzero((_C - _J).ravel() % 12 == k) for k in range(12)])


class SongBars:
    """One song's bars, ready to compare: where each starts, unit chords and
    bass (weighted, so a plain product is the blend), and the level (0-1
    against the song's own loud bars)."""
    __slots__ = ("starts", "flat", "padded", "level", "level_padded", "bar")

    def __init__(self, starts, notes, level):
        self.starts = np.asarray(starts, dtype=np.float64)
        v = np.asarray(notes, dtype=np.float32).reshape(-1, 2, 12)
        n = np.linalg.norm(v, axis=2, keepdims=True)
        notes = np.divide(v, n, out=np.zeros_like(v), where=n > 0) * _SCALE
        self.padded = np.concatenate([np.zeros((1, 2, 12), np.float32), notes])
        self.flat = self.padded[1:].reshape(-1, 12)
        self.level_padded = np.concatenate(
            [np.zeros(1, np.float32), np.asarray(level, dtype=np.float32) / 255.0])
        self.level = self.level_padded[1:]
        gaps = np.diff(self.starts)
        self.bar = float(np.median(gaps)) if len(gaps) else 2.0


# ── The rows ──────────────────────────────────────────────────────────────────

def bar_lines(sections: Sequence[Dict]) -> np.ndarray:
    """Every bar line of a song: its sections' downbeats, in order, once."""
    ts = sorted({round(float(t), 3) for s in sections or []
                 for t in (s.get("downbeats") or [])})
    out: List[float] = []
    for t in ts:
        if not out or t - out[-1] > 0.2:
            out.append(t)
    return np.asarray(out, dtype=np.float32)


def grid_key(lines: np.ndarray) -> int:
    return zlib.crc32(np.asarray(lines, dtype=np.float32).tobytes())


def _windows(frames, lines: np.ndarray):
    """(first, last) frame of each bar."""
    step = float(frames.step)
    bar = float(np.median(np.diff(lines))) if len(lines) > 1 else 2.0
    ends = np.append(lines[1:], lines[-1] + bar)
    ends = np.minimum(ends, lines + 1.5 * bar)       # a gap between sections
    n = frames.n_frames()
    a = np.clip((lines / step).astype(int), 0, n)
    b = np.clip(np.ceil(ends / step).astype(int), 0, n)
    return a, np.maximum(a, b)


def _bar_means(matrix: Optional[np.ndarray], a, b) -> np.ndarray:
    m = np.zeros((len(a), 0 if matrix is None else matrix.shape[0]), dtype=np.float64)
    if matrix is None:
        return m
    total = np.concatenate([np.zeros((matrix.shape[0], 1)),
                            np.cumsum(matrix, axis=1, dtype=np.float64)], axis=1)
    n = np.maximum(b - a, 1)
    return ((total[:, b] - total[:, a]) / n).T


def _bytes(chroma: np.ndarray, n: int) -> np.ndarray:
    if chroma.shape[1] != 12:
        return np.zeros((n, 12), dtype=np.uint8)
    top = chroma.max(axis=1, keepdims=True)
    return np.round(255.0 * np.divide(np.maximum(chroma, 0.0), top,
                                      out=np.zeros_like(chroma),
                                      where=top > 1e-9)).astype(np.uint8)


def measure(lines: np.ndarray, instrumental, bass) -> Optional[Dict]:
    """The stored rows of one song from its instrumental's and bass's frames:
    {starts, notes, level}, or None when there is nothing to average."""
    if instrumental is None or instrumental.chroma is None or len(lines) < MIN_BARS:
        return None
    a, b = _windows(instrumental, lines)
    chords = _bytes(_bar_means(instrumental.chroma, a, b), len(lines))
    low = np.zeros((len(lines), 12), dtype=np.uint8)
    if bass is not None and bass.chroma is not None:
        low = _bytes(_bar_means(bass.chroma, *_windows(bass, lines)), len(lines))
    level = np.zeros(len(lines))
    if instrumental.curves is not None:
        from analysis.timeseries import CURVE_ROWS
        level = _bar_means(instrumental.curves[[CURVE_ROWS.index("rms")]], a, b)[:, 0]
    loud = float(np.quantile(level, 0.9)) if len(level) else 0.0
    if loud > 1e-9:
        level = np.clip(level / loud, 0.0, 1.0)
    return {"starts": np.asarray(lines, dtype=np.float32),
            "notes": np.stack([chords, low], axis=1),
            "level": np.round(level * 255.0).astype(np.uint8)}


def bars_for_songs(song_ids: Iterable[int], sections_of: Callable[[int], list],
                   db_path=None) -> Dict[int, Optional[SongBars]]:
    """{song_id: its bars or None}. The stored rows are used while the stems
    and the bar lines they were averaged on are the ones the song has now; any
    other song is averaged from its sidecars here and stored for the next run.
    A song with no sidecar keeps what is stored on the same bar lines."""
    from database import alignment
    ids = sorted({int(s) for s in song_ids if s is not None})
    stored, hashes = alignment.song_bars(ids, db_path=db_path)
    out: Dict[int, Optional[SongBars]] = {}
    fresh = []
    for sid in ids:
        lines = bar_lines(sections_of(sid))
        key, frames = grid_key(lines), hashes.get(sid)
        hit = stored.get(sid)
        same = hit is not None and hit["grid_key"] == key \
            and hit["version"] == VERSION
        if same and (frames is None or hit["frames_key"] == frames["key"]):
            out[sid] = SongBars(hit["starts"], hit["notes"], hit["level"])
            continue
        out[sid] = None
        if frames is None or len(lines) < MIN_BARS:
            continue
        got = _from_sidecars(sid, frames["pipeline"], lines, db_path)
        if got is not None:
            fresh.append({"song_id": sid, "version": VERSION, "grid_key": key,
                          "frames_key": frames["key"], **got})
            out[sid] = SongBars(got["starts"], got["notes"], got["level"])
    if fresh:
        alignment.put_song_bars(fresh, db_path=db_path)
    return out


def _from_sidecars(song_id: int, pipeline: str, lines: np.ndarray, db_path):
    try:
        from analysis import timeseries
        return measure(lines,
                       timeseries.read(song_id, "instrumental", pipeline, db_path=db_path),
                       timeseries.read(song_id, "bass", pipeline, db_path=db_path))
    except Exception:  # noqa: BLE001 — unmeasured, never a failed run
        log.warning("could not average song %s's bars", song_id, exc_info=True)
        return None


# ── The comparison ────────────────────────────────────────────────────────────

def _price() -> np.ndarray:
    from matcher.harmony import TRANSPOSE_PRICE, _TRANSPOSE_COST
    return TRANSPOSE_PRICE * _TRANSPOSE_COST


class Landings:
    """One vocal section compared with a bed at each of several landing bars
    (``compare``). ``net[k]`` is landing k's agreement less what its transpose
    costs, -1 where the overlap is too short to say."""
    __slots__ = ("net", "_x", "_cost_net", "_level")

    def __init__(self, x, cost_net, net, level):
        self._x, self._cost_net, self.net, self._level = x, cost_net, net, level

    def part(self, lo: int, hi: int) -> "Landings":
        """The landings lo..hi alone (one bed section's, of a call for many)."""
        return Landings(self._x[lo:hi], self._cost_net[lo:hi], self.net[lo:hi],
                        self._level[lo:hi])

    def notes(self) -> np.ndarray:
        """The most original_notes could be at each landing."""
        return np.clip((self._x.max(axis=1) - NOTES_FLOOR) / NOTES_SPAN + 1e-4, 0.0, 1.0)

    def ceilings(self) -> List[float]:
        """The most ``terms`` could score at each landing (a perfect balance);
        a landing that says nothing takes the typical match."""
        notes = self.notes()
        best = BLEND["notes"] * notes + BLEND["balance"] + BLEND["level"] * self._level + 2e-4
        return [ORIGINAL_TYPICAL if x < 0.0 else top
                for x, top in zip(self.net, best.tolist())]

    def order(self, bars: Sequence[int]) -> Optional[List[int]]:
        """The bed bars to try, best match first; ``bars`` names each landing's.
        The first bar keeps its place unless another beats it by its margin,
        and one with too little left to compare is left out. None: nothing to
        choose by."""
        net = self.net
        if max(net) < 0.0:
            return None
        worth = [x - (LANDING_MARGIN if k else 0.0) for x, k in zip(net, bars)]
        return [bars[j] for j in sorted((j for j, x in enumerate(net) if x >= 0.0),
                                       key=lambda j: (-worth[j], j))]

    def at(self, k: int, shift: Optional[int] = None) -> Optional[Dict]:
        """{notes, level, shift, confidence} at landing k, moved by the best
        transpose or by ``shift``."""
        if self.net[k] < 0.0:
            return None
        row = self._cost_net[k]
        s = int(row.argmax())
        peak, runner = float(row[s]), float(np.partition(row, 10)[10])
        if shift is not None:
            s = int(shift) % 12
        return {"notes": min(1.0, max(0.0, (float(self._x[k, s]) - NOTES_FLOOR) / NOTES_SPAN)),
                "level": float(self._level[k]), "shift": s if s <= 6 else s - 12,
                "confidence": max(0.0, 1.0 - runner / peak) if peak > 1e-9 else 0.0}


def compare(own: Optional[SongBars], new: Optional[SongBars], d_v: float,
            v_end: float, lands: Sequence[float], b_end,
            rate: float) -> Optional[Landings]:
    """A vocal section whose phrase downbeat ``d_v`` meets each of ``lands`` on
    the bed, ending at ``b_end`` (one time, or one per landing). None when
    either song has no bars or the section is too short.

    At each landing the bed is moved by the transpose at which its chords and
    bass best meet the original's over the overlap's bars, net of what moving
    it costs (harmony.TRANSPOSE_PRICE)."""
    if own is None or new is None or not len(lands):
        return None
    lo = int(own.starts.searchsorted(d_v - 0.25 * own.bar))
    hi = int(own.starts.searchsorted(v_end - 0.5 * own.bar))
    if hi - lo < MIN_BARS:
        return None
    # The middle of each of the vocal's bars, on the bed's clock.
    at = np.add.outer(np.asarray(lands, dtype=np.float64),
                      (own.starts[lo:hi] + 0.5 * own.bar - d_v) * rate)
    idx = new.starts.searchsorted(at, "right")          # 0 = before the first bar
    idx[at >= np.asarray(b_end, dtype=np.float64).reshape(-1, 1)] = 0
    counts = np.count_nonzero(idx, axis=1)
    n = np.maximum(counts, 1)
    # new.padded[0] is an empty bar, so what falls off the bed adds nothing.
    G = own.flat[2 * lo:2 * hi].T @ new.padded[idx].reshape(len(at), -1, 12)
    # Both sides carry sqrt(weight), so the sum is the chords-and-bass blend.
    x = G.reshape(len(at), 144)[:, _DIAG].sum(axis=2) / n[:, None]
    cost_net = x - _PRICE
    net = np.where(counts >= MIN_BARS, np.maximum(cost_net.max(axis=1), 0.0), -1.0)
    gap = np.abs(own.level[lo:hi] - new.level_padded[idx]) * (idx > 0)
    return Landings(x, cost_net, net.tolist(), 1.0 - gap.sum(axis=1) / n)


def balance(vocal: Dict, bed: Dict) -> Optional[float]:
    """How alike the two sections' instrumentals spread over the eight bands
    (1 = the same balance)."""
    a, b = vocal.get("band_energy_bed"), bed.get("band_energy_bed")
    if not a or not b or len(a) != len(b):
        return None
    ta, tb = sum(a), sum(b)
    if ta <= 0 or tb <= 0:
        return None
    return 1.0 - 0.5 * sum(abs(x / ta - y / tb) for x, y in zip(a, b))


def terms(found: Dict, vocal: Dict, bed: Dict) -> Dict:
    """The stored columns of one placed pairing. Rounded here, once: the total
    is priced from what is stored."""
    even = balance(vocal, bed)
    even = 0.5 if even is None else even
    score = (BLEND["notes"] * found["notes"] + BLEND["balance"] * even
             + BLEND["level"] * found["level"])
    return {"score_original": round(score, 4),
            "original_notes": round(found["notes"], 4),
            "original_balance": round(even, 4),
            "original_level": round(found["level"], 4),
            "original_shift": found["shift"],
            "original_confidence": round(found["confidence"], 4)}


_PRICE = _price()
