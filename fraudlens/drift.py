"""Data-drift monitoring with the Population Stability Index (PSI).

PSI = Σ (live% − ref%) · ln(live% / ref%) over quantile bins of the reference distribution.
Rule of thumb: < 0.1 stable · 0.1–0.25 moderate shift · > 0.25 significant shift (investigate / retrain).
"""

from __future__ import annotations

import numpy as np

STABLE, MODERATE = 0.1, 0.25


def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    reference, live = np.asarray(reference, float), np.asarray(live, float)
    if len(reference) == 0 or len(live) == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant feature: compare share of the constant value
        same_ref, same_live = 1.0, float(np.mean(live == reference[0]))
        return float(_term(same_ref, same_live) + _term(1 - same_ref, 1 - same_live))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    live_pct = np.histogram(live, edges)[0] / len(live)
    return float(sum(_term(r, lv) for r, lv in zip(ref_pct, live_pct)))


def _term(r: float, l: float, eps: float = 1e-4) -> float:  # noqa: E741
    r, l = max(r, eps), max(l, eps)  # noqa: E741
    return (l - r) * np.log(l / r)


def status(value: float) -> str:
    return "stable" if value < STABLE else "moderate" if value < MODERATE else "significant"


def drift_report(
    reference: np.ndarray,
    live: np.ndarray,
    feature_names: list[str],
    ref_scores: np.ndarray | None = None,
    live_scores: np.ndarray | None = None,
    skip: set[str] | None = None,
) -> dict:
    from .features import DRIFT_SKIP

    skip = DRIFT_SKIP if skip is None else skip
    features = {name: round(psi(reference[:, i], live[:, i]), 4) for i, name in enumerate(feature_names) if name not in skip}
    worst = sorted(features.items(), key=lambda kv: -kv[1])
    out = {
        "features": features,
        "top_drifted": [{"feature": k, "psi": v, "status": status(v)} for k, v in worst[:8]],
        "n_significant": sum(v >= MODERATE for v in features.values()),
        "n_moderate": sum(STABLE <= v < MODERATE for v in features.values()),
    }
    if ref_scores is not None and live_scores is not None:
        s = round(psi(ref_scores, live_scores), 4)
        out["score_psi"] = s
        out["score_status"] = status(s)
    out["retrain_recommended"] = out["n_significant"] > 0 or out.get("score_status") == "significant"
    return out
