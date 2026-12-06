"""Training & evaluation.

* **Time-based split** (train → validate → test in chronological order). A random split would leak
  future behaviour into training and overstate performance.
* **Models**: gradient-boosted trees (scikit-learn HistGradientBoosting, or XGBoost if installed) on
  behavioural features, compared against a logistic-regression baseline and a hand-written rules
  baseline. An IsolationForest anomaly score can be added as an extra feature (``use_iso``); it is
  off by default because in our ablation it lowered PR-AUC slightly and made scoring ~13x slower.
* **Imbalance**: class weighting during training; evaluation with PR-AUC (not accuracy — 99.7% of
  transactions are legitimate, so "predict nothing" is 99.7% accurate).
* **Threshold** chosen on the validation set to hit a target precision (alert quality), then frozen
  and reported on the untouched test set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build_matrix
from .simulate import Transaction


@dataclass
class FraudModel:
    """Bundle that is persisted and served: anomaly detector + classifier + decision threshold."""

    clf: object
    iso: IsolationForest | None
    threshold: float
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    kind: str = "hgb"

    def _augment(self, X: np.ndarray) -> np.ndarray:
        if self.iso is None:
            return X
        return np.column_stack([X, -self.iso.score_samples(X)])

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._augment(np.atleast_2d(X)))[:, 1]

    def score_one(self, feats: dict[str, float]) -> float:
        return float(self.score(np.array([[feats[k] for k in self.features]]))[0])


def time_split(txns: list[Transaction], fractions=(0.7, 0.15)) -> tuple[slice, slice, slice]:
    """Indices for chronologically ordered train/val/test blocks (txns must be time-sorted)."""
    n = len(txns)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    return slice(0, a), slice(a, b), slice(b, n)


def _weights(y: np.ndarray) -> np.ndarray:
    pos = max(int(y.sum()), 1)
    w = np.ones(len(y))
    w[y == 1] = min((len(y) - pos) / pos, 50.0)  # cap so a handful of frauds don't dominate
    return w


def _fit_kwargs(kind: str, w: np.ndarray) -> dict:
    # scikit-learn pipelines need the step-prefixed name for sample weights
    return {"logisticregression__sample_weight": w} if kind == "logreg" else {"sample_weight": w}


def make_classifier(kind: str = "hgb", seed: int = 0):
    if kind == "xgb":
        from xgboost import XGBClassifier  # optional dependency

        return XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr", random_state=seed
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    raise ValueError(f"unknown model kind {kind!r}")


def threshold_for_precision(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Lowest threshold whose precision ≥ target on validation data (max recall subject to precision)."""
    p, r, t = precision_recall_curve(y, scores)
    ok = np.where(p[:-1] >= target)[0]
    if len(ok) == 0:
        return float(t[np.argmax(p[:-1])])
    best = ok[np.argmax(r[:-1][ok])]
    return float(t[best])


def evaluate_scores(y: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray, scenarios: list[str] | None = None) -> dict:
    pred = scores >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fraud_amt = float(amounts[y == 1].sum())
    out = {
        "pr_auc": round(float(average_precision_score(y, scores)), 4) if y.any() else float("nan"),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4) if 0 < y.sum() < len(y) else float("nan"),
        "threshold": round(threshold, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "fraud_amount_caught_pct": round(100 * float(amounts[(y == 1) & pred].sum()) / fraud_amt, 2) if fraud_amt else 0.0,
        "alerts_per_1k": round(1000 * float(pred.mean()), 2),
        "n": int(len(y)),
        "n_fraud": int(y.sum()),
    }
    if scenarios is not None:
        per = {}
        for sc in sorted(set(scenarios) - {"legit"}):
            mask = np.array([s == sc for s in scenarios])
            per[sc] = round(float(pred[mask].mean()), 3) if mask.any() else None
        out["recall_by_scenario"] = per
    return out


@dataclass
class TrainReport:
    model: FraudModel
    metrics: dict  # test-set metrics of the chosen model
    baselines: dict  # name -> test metrics
    val_metrics: dict
    train_seconds: float
    data: dict
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    amounts_test: np.ndarray | None = None
    X_train_sample: np.ndarray | None = None


def rules_baseline(X: np.ndarray) -> np.ndarray:
    """What a team might start with: hand-tuned if-then rules, expressed as a 0-1 score."""
    f = {k: X[:, i] for i, k in enumerate(FEATURES)}
    score = (
        0.35 * (f["amount_to_user_mean"] > 5)
        + 0.25 * (f["txn_count_10m"] >= 3)
        + 0.2 * (f["speed_kmh"] > 900)
        + 0.1 * f["is_new_device"]
        + 0.1 * f["is_night"]
    )
    return score.astype(float)


def train(
    txns: list[Transaction], kind: str = "hgb", target_precision: float = 0.8, use_iso: bool = False, seed: int = 0, refit: bool = True
) -> TrainReport:
    X, y = build_matrix(txns)
    amounts = np.array([t.amount for t in txns])
    scen = [t.scenario for t in txns]
    tr, va, te = time_split(txns)

    start = time.perf_counter()
    iso = None
    if use_iso:
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed)
        iso.fit(X[tr][y[tr] == 0][:50_000])  # fit "normal" behaviour on legitimate training traffic
    model = FraudModel(make_classifier(kind, seed), iso, 0.5, kind=kind)
    model.clf.fit(model._augment(X[tr]), y[tr], **_fit_kwargs(kind, _weights(y[tr])))
    train_s = time.perf_counter() - start

    model.threshold = threshold_for_precision(y[va], model.score(X[va]), target_precision)
    val_metrics = evaluate_scores(y[va], model.score(X[va]), model.threshold, amounts[va])
    if refit:
        # Recent data matters most in fraud (new patterns appear at the end of the window), so after the
        # threshold is chosen, refit on train+validation. The test block stays untouched for evaluation.
        trva = slice(0, va.stop)
        if iso is not None:
            iso.fit(X[trva][y[trva] == 0][:50_000])
        model.clf.fit(model._augment(X[trva]), y[trva], **_fit_kwargs(kind, _weights(y[trva])))
    test_metrics = evaluate_scores(y[te], model.score(X[te]), model.threshold, amounts[te], scen[te])

    baselines = {}
    lr = FraudModel(make_classifier("logreg"), None, 0.5, kind="logreg")
    lr.clf.fit(X[tr], y[tr], logisticregression__sample_weight=_weights(y[tr]))
    lr.threshold = threshold_for_precision(y[va], lr.score(X[va]), target_precision)
    baselines["logistic_regression"] = evaluate_scores(y[te], lr.score(X[te]), lr.threshold, amounts[te], scen[te])
    rb_val, rb_te = rules_baseline(X[va]), rules_baseline(X[te])
    baselines["rules"] = evaluate_scores(y[te], rb_te, threshold_for_precision(y[va], rb_val, target_precision), amounts[te], scen[te])

    data = {
        "n_txns": len(txns),
        "fraud_rate": round(float(y.mean()), 5),
        "train": int(y[tr].size),
        "val": int(y[va].size),
        "test": int(y[te].size),
        "train_fraud": int(y[tr].sum()),
        "test_fraud": int(y[te].sum()),
    }
    rng = np.random.default_rng(seed)
    sample = X[tr][rng.choice(int(y[tr].size), size=min(5000, int(y[tr].size)), replace=False)]
    return TrainReport(model, test_metrics, baselines, val_metrics, train_s, data, X[te], y[te], amounts[te], sample)
