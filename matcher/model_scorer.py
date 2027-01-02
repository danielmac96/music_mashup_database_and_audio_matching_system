"""matcher/model_scorer.py — load and serve the active learned model.

matcher/learning.py trains the models, saves each as a joblib bundle and
registers it in the ``models`` table. load_active_model() + model_score() read
the active one; both degrade gracefully (return None / fall back to the
heuristic) so a missing or broken model never breaks scoring.

The bundle dict shape (also what api/routes/mashups.scorer_status reads):
    {estimator, feature_names, version, metrics, algo, name}
where ``metrics`` carries ``roc_auc`` (the badge/AUC column).
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from database.models import DB_PATH, get_conn

log = logging.getLogger(__name__)

# ── Serve ─────────────────────────────────────────────────────────────────────
#
# Cache the active bundle keyed by (file_path, mtime) so re-scoring the library
# doesn't re-read the joblib file per call, while a freshly-trained/activated
# model is still picked up (its path or mtime differs).
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, float], dict] = {}


def _feature_names_match(bundle: dict) -> bool:
    """Refuse a model trained on a different feature vector.

    model_score orders the row by the bundle's own feature_names, so a stale
    name simply is not present in the dict and _coerce turns it into 0.0 — the
    model would keep scoring, on zeros, with no error anywhere. Falling back to
    the heuristic is the honest failure. Retrain to re-enable the model.
    """
    try:
        from matcher.features import FEATURE_NAMES
    except Exception:  # noqa: BLE001
        return True                      # cannot verify; do not block scoring
    trained = list(bundle.get("feature_names") or [])
    if trained == list(FEATURE_NAMES):
        return True
    log.warning(
        "Active model was trained on a different feature set — falling back to "
        "the heuristic. Retrain. missing=%s unexpected=%s",
        sorted(set(FEATURE_NAMES) - set(trained)),
        sorted(set(trained) - set(FEATURE_NAMES)))
    return False


def load_active_model(db_path: Path = DB_PATH) -> Optional[dict]:
    """Load the active model's bundle, or None when none is active or loading
    fails. Never raises — scoring falls back to the heuristic on None."""
    try:
        conn = get_conn(db_path)
        try:
            row = conn.execute(
                "SELECT file_path FROM models WHERE active=1 "
                "ORDER BY id DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        if not row or not row["file_path"]:
            return None
        path = Path(row["file_path"])
        if not path.exists():
            log.warning("Active model file missing: %s", path)
            return None
        key = (str(path), path.stat().st_mtime)
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
        if cached is not None:
            return cached
        import joblib
        bundle = joblib.load(path)
        if not _feature_names_match(bundle):
            return None
        with _CACHE_LOCK:
            _CACHE[key] = bundle
        return bundle
    except Exception:  # noqa: BLE001 — model loading must never break scoring
        log.exception("load_active_model failed")
        return None


def model_score(feats: dict, bundle: dict) -> float:
    """Probability in [0,1] that ``feats`` is a good mashup, per the model. Orders
    ``feats`` by the bundle's own feature_names so a model always reads the columns
    it was trained on."""
    names = bundle["feature_names"]
    row = np.asarray([[_coerce(feats.get(n)) for n in names]], dtype=np.float64)
    proba = bundle["estimator"].predict_proba(row)[0][1]
    return float(np.clip(proba, 0.0, 1.0))


def model_score_batch(feats_list: list, bundle: dict) -> list:
    """model_score for many pairs at once — one predict_proba call instead of
    one per pair. Same ordering rule (the bundle's own feature_names) and the
    same clipping, so a batch of one is identical to model_score.

    Library-wide scoring calls this tens of thousands of times' worth of rows;
    per-row predict_proba spends nearly all of its time in scikit-learn's
    validation and dispatch, not in the model."""
    names = bundle["feature_names"]
    if not feats_list:
        return []
    # _coerce for the whole matrix at once: a missing value reads NaN, and
    # anything that is not finite is 0.
    try:
        X = np.array([[f.get(n) for n in names] for f in feats_list], dtype=np.float64)
        X[~np.isfinite(X)] = 0.0
    except (TypeError, ValueError):
        X = np.asarray([[_coerce(f.get(n)) for n in names] for f in feats_list],
                       dtype=np.float64)
    proba = bundle["estimator"].predict_proba(X)[:, 1]
    return np.clip(proba, 0.0, 1.0).tolist()


def _coerce(val) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if np.isfinite(f) else 0.0


def feature_contributions(feats: dict, bundle: dict, top_n: int = 3) -> list:
    """The features pushing this pair up or down, for the row's "why".

    Without this you cannot tell a well-ranked list from a plausible-looking
    one, and you will not trust it enough to skip auditioning. Returns
    [{feature, direction, weight}], strongest first. Empty when the model shape
    does not expose usable coefficients — better nothing than a fabricated
    explanation.
    """
    import numpy as np

    names = bundle.get("feature_names") or []
    if not names:
        return []
    x = np.asarray([float(feats.get(n) or 0.0) for n in names], dtype=np.float64)

    est = bundle.get("estimator")
    coef = None
    # Unwrap calibration and pipeline layers to find a linear model.
    for candidate in (est, getattr(est, "estimator", None)):
        if candidate is None:
            continue
        inner = candidate
        if hasattr(inner, "named_steps"):
            inner = list(inner.named_steps.values())[-1]
        if hasattr(inner, "coef_"):
            coef = np.asarray(inner.coef_).ravel()
            break
    if coef is None or coef.shape[0] != x.shape[0]:
        return []

    contrib = coef * x
    order = np.argsort(-np.abs(contrib))[:top_n]
    return [
        {"feature": names[i],
         "direction": "up" if contrib[i] >= 0 else "down",
         "weight": round(float(abs(contrib[i])), 4)}
        for i in order if abs(contrib[i]) > 1e-9
    ]
