"""matcher/harmony.py — measure the harmonic clash instead of looking it up
(Phase E.2).

`key_score` is the heaviest weight in the ranking, and it was a five-value
Camelot lookup derived from ONE key per track, estimated by correlating a
*whole-track mean* chroma against Krumhansl profiles. Every assumption in that
chain breaks on real material:

  * records modulate, and the chorus is frequently not the key the whole-track
    mean reports;
  * a mean chroma over an entire pop record is close to a chromatic smear;
  * Camelot compatibility is a DJ heuristic about SCALES. It says nothing about
    whether this vocal's actual notes land on that bed's actual chord tones. Two
    tracks can both be 8A and clash hard; two can be a tritone apart and work
    because the vocal only ever sings the fifth.

So: cross-correlate the two sections' chroma over all 12 transpositions. The
argmax is the optimal shift, measured rather than derived; the peak is the fit;
and the ratio of the peak to the runner-up says how much to trust it.

Pure numpy. The section chroma this reads is computed and stored by
analysis/structure.py, which was already computing it and throwing it away.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

N_PITCH_CLASSES = 12

# A fit below this is a genuine clash rather than a compromise.
CLASH_THRESHOLD = 0.55

# Semitone distances from the vocal's tonic where a bed's bass root is actively
# unpleasant: a minor second grinds, a tritone destabilises the key.
_BASS_CLASH_INTERVALS = (1, 6, 11)

# How much a bass clash discounts the harmonic fit. A clash is a real problem
# but a fixable one — high-pass the bed — so it is a penalty, not a veto.
BASS_CLASH_PENALTY = 0.25


# _ROTATIONS[k, j] = (j - k) mod 12, so b[_ROTATIONS][k] == np.roll(b, k).
_ROTATIONS = (np.arange(N_PITCH_CLASSES)[None, :]
              - np.arange(N_PITCH_CLASSES)[:, None]) % N_PITCH_CLASSES


# How much harmonic fit (0-1) a transpose has to buy before it is worth
# making: the shift chosen maximises fit − TRANSPOSE_PRICE × the effort cost
# of that transpose (0 within ±1 st, 1 at ±6 — matcher/effort.transpose_cost).
# At 0.4 a five-semitone move must gain 0.32 of fit over leaving the bed alone.
TRANSPOSE_PRICE = 0.4


def _transpose_costs() -> np.ndarray:
    from matcher.effort import transpose_cost
    return np.array([transpose_cost(_fold(k)) for k in range(N_PITCH_CLASSES)])


def _vec(chroma: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """A finite, L2-normalised 12-vector, or None when unusable."""
    if chroma is None:
        return None
    v = np.asarray(chroma, dtype=float)
    if v.shape != (N_PITCH_CLASSES,) or not np.all(np.isfinite(v)):
        return None
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return None
    return v / n


def _vec_of(chroma, cache: Optional[dict]) -> Optional[np.ndarray]:
    """_vec, remembered per chroma list for a scoring run: one section's chroma
    is normalised once, not once per partner. ``cache`` is the run's; the list
    is held beside its vector so its id cannot be reused."""
    if cache is None or chroma is None:
        return _vec(chroma)
    key = ("chroma", id(chroma))
    hit = cache.get(key)
    if hit is None or hit[0] is not chroma:
        hit = cache[key] = (chroma, _vec(chroma))
    return hit[1]


def _fold(shift: int) -> int:
    """A rotation 0-11 as the smallest signed transposition, in [-6, +6]."""
    s = shift % N_PITCH_CLASSES
    return s if s <= 6 else s - N_PITCH_CLASSES


def harmonic_fit(vocal_chroma: Optional[Sequence[float]],
                 bed_chroma: Optional[Sequence[float]],
                 cache: Optional[dict] = None) -> Dict:
    """How well two sections' harmony agrees, and what shift makes it agree.

    Returns {fit, shift, confidence, known}:
      fit        — 0-1, the normalised correlation at the best transposition;
      shift      — semitones to move the BED, in [-6, +6];
      confidence — peak / runner-up, mapped to 0-1. A pair that fits equally
                   well at two different transpositions is telling you the
                   estimate is not worth acting on;
      known      — False when either side has no usable chroma, in which case
                   fit is the neutral 0.5 and shift is 0. Callers must fall back
                   to the Camelot estimate rather than trusting a made-up 0.
    """
    v = _vec_of(vocal_chroma, cache)
    b = _vec_of(bed_chroma, cache)
    if v is None or b is None:
        return {"fit": 0.5, "shift": 0, "confidence": 0.0, "known": False}

    # Correlation of the vocal against the bed rotated by every semitone. Both
    # are unit vectors, so each dot product is a cosine in [-1, 1]. Row k of
    # b[_ROTATIONS] is np.roll(b, k): one gather instead of twelve rolls, which
    # was most of the cost of a re-score's harmony pass.
    scores = b[_ROTATIONS] @ v
    # Mapped from [-1, 1] onto [0, 1], so an anti-correlated runner-up does
    # not produce a negative confidence.
    fit01 = (scores + 1.0) / 2.0
    # A transpose is not free: a phase-vocoded bed five semitones off sounds
    # it, and a vocal one Camelot step from its bed (A minor over E minor)
    # already works untransposed. The chosen shift is the best fit NET of what
    # moving the bed that far costs (_TRANSPOSE_COST); the reported fit is the
    # plain fit at that shift.
    net = fit01 - TRANSPOSE_PRICE * _TRANSPOSE_COST
    best = int(np.argmax(net))
    ordered = np.sort(net)[::-1]
    peak_net = float(ordered[0])
    runner_net = float(ordered[1]) if len(ordered) > 1 else 0.0
    confidence = float(np.clip(1.0 - (runner_net / peak_net) if peak_net > 1e-9 else 0.0,
                               0.0, 1.0))

    return {
        "fit": float(np.clip(fit01[best], 0.0, 1.0)),
        "shift": _fold(best),
        "confidence": confidence,
        "known": True,
    }


def bass_clash(vocal_chroma: Optional[Sequence[float]],
               bed_bass_chroma: Optional[Sequence[float]],
               shift: int = 0, cache: Optional[dict] = None) -> Dict:
    """Whether the bed's bass root fights the vocal's tonic after transposing.

    Root clash in the low end is the most common reason a technically
    key-compatible mashup sounds wrong, and it is invisible to a full-spectrum
    chroma dominated by pads and hi-hats. It is also the most fixable problem in
    the list — high-pass the bed — so this reports advice, not a veto.

    Returns {clash, interval, advice, known}.
    """
    v = _vec_of(vocal_chroma, cache)
    b = _vec_of(bed_bass_chroma, cache)
    if v is None or b is None:
        return {"clash": False, "interval": None, "advice": None, "known": False}

    tonic = int(np.argmax(v))
    bed_root = (int(np.argmax(b)) + int(shift)) % N_PITCH_CLASSES
    interval = (bed_root - tonic) % N_PITCH_CLASSES
    clash = interval in _BASS_CLASH_INTERVALS
    advice = None
    if clash:
        name = {1: "a semitone", 11: "a semitone", 6: "a tritone"}[interval]
        advice = (f"the bed's bass root sits {name} from the vocal's tonic — "
                  "high-pass the bed around 120 Hz and let the vocal track's "
                  "low end carry it")
    return {"clash": clash, "interval": int(interval), "advice": advice,
            "known": True}


def _side_chroma(section: Optional[dict], stem_key: str):
    """The chroma to judge one side of a pair on.

    Prefers the stem that will actually be in the mashup — the vocal stem on the
    top side, the instrumental stem on the bed side — and falls back to the
    full-mix chroma for tracks analysed before those were stored.

    This distinction is not cosmetic. Read off the full mix, the "vocal" side's
    chroma is mostly the original arrangement, so the transposition this module
    measures is the one that aligns two backing tracks, neither of which survives
    into the mashup. The whole point of measuring rather than looking up the
    Camelot wheel is to answer the question about the audio that gets layered.
    """
    s = section or {}
    return s.get(stem_key) or s.get("chroma")


def section_harmony(vocal_section: Optional[dict],
                    bed_section: Optional[dict],
                    cache: Optional[dict] = None) -> Dict:
    """The full harmonic verdict for one (vocal section, bed section) pair.

    Combines the measured fit with the bass-clash penalty and carries the advice
    through, so the ranked row, the plan and the exported README all describe
    the same problem in the same words.
    """
    v = _side_chroma(vocal_section, "chroma_vocal")
    b = _side_chroma(bed_section, "chroma_bed")
    fit = harmonic_fit(v, b, cache)
    clash = bass_clash(v, (bed_section or {}).get("bass_chroma"), fit["shift"], cache)

    score = fit["fit"]
    if fit["known"] and clash["clash"]:
        score = float(np.clip(score * (1.0 - BASS_CLASH_PENALTY), 0.0, 1.0))

    return {
        "harmonic_fit": score,
        "raw_fit": fit["fit"],
        "shift": fit["shift"],
        "confidence": fit["confidence"],
        "known": fit["known"],
        "bass_clash": clash["clash"],
        "advice": clash["advice"],
        "is_clash": fit["known"] and score < CLASH_THRESHOLD,
    }


# How much of a pair's key term the original match carries where it was measured;
# the rest is the vocal's own notes over the new bed.
ORIGINAL_SHARE = 0.5


def pair_harmony(vocal_section: Optional[dict], bed_section: Optional[dict],
                 placed: Optional[dict] = None,
                 cache: Optional[dict] = None) -> Dict:
    """``section_harmony``, with the original match's word on it when the
    pairing carries one (``original_notes`` / ``original_shift``,
    matcher/original.py). The transpose is then the original match's — the one
    that puts the new bed's chords and bass on those the vocal was written over,
    a far sharper reading than a melody's notes — the vocal's notes are judged
    at that transpose, and the fit is half each. A transpose chosen by hand
    (``chosen_shift``, matcher/corrections.py) is judged instead of either."""
    h = section_harmony(vocal_section, bed_section, cache=cache)
    notes = (placed or {}).get("original_notes")
    chosen = (placed or {}).get("chosen_shift")
    shift = (placed or {}).get("original_shift") if chosen is None else chosen
    if shift is None or (notes is None and (chosen is None or not h["known"])):
        return h
    shift = int(shift)
    fit, clash = float(notes or 0.0), {"clash": False, "advice": None}
    v = _vec_of(_side_chroma(vocal_section, "chroma_vocal"), cache)
    b = _vec_of(_side_chroma(bed_section, "chroma_bed"), cache)
    if h["known"]:
        raw = float(np.clip((float(b[_ROTATIONS[shift % N_PITCH_CLASSES]] @ v) + 1.0) / 2.0,
                            0.0, 1.0))
        clash = bass_clash(_side_chroma(vocal_section, "chroma_vocal"),
                           (bed_section or {}).get("bass_chroma"), shift, cache)
        if clash["clash"]:
            raw *= 1.0 - BASS_CLASH_PENALTY
        fit = raw if notes is None else (1.0 - ORIGINAL_SHARE) * raw + ORIGINAL_SHARE * fit
    return {"harmonic_fit": fit, "raw_fit": fit, "shift": shift,
            "confidence": (h["confidence"] if notes is None
                           else float(placed.get("original_confidence") or 0.0)),
            "known": True, "bass_clash": clash["clash"], "advice": clash["advice"],
            "is_clash": fit < CLASH_THRESHOLD}


_TRANSPOSE_COST = _transpose_costs()
