"""Reproducible concept-drift experiment (results are reported in the README).

For each seed:
  1. Simulate 45 days. From day 30 a NEW fraud pattern appears (gift-card cash-out).
  2. Model A is trained on days 0-29 (it has never seen the new pattern).
  3. Model B is retrained on days 0-39 (threshold on validation, refit on train+validation).
  4. Both are evaluated by streaming the SAME unseen period, days 40-44.
  5. Input-feature drift (PSI vs. A's training data) is computed on that period.

    python scripts/drift_experiment.py --seeds 7 11 23
"""

import argparse
import json
import statistics as st

import numpy as np

from fraudlens.cli import split_at
from fraudlens.drift import drift_report
from fraudlens.features import FEATURES
from fraudlens.model import train
from fraudlens.simulate import simulate
from fraudlens.stream import replay_evaluate


def run(seed: int, users: int = 3000) -> dict:
    txns = simulate(n_users=users, days=45, fraud_users=0.08, seed=seed, drift_after_day=30)
    hist30, _ = split_at(txns, 30)
    hist40, fut40 = split_at(txns, 40)
    a = train(hist30, seed=seed)
    b = train(hist40, seed=seed)
    sa, svc = replay_evaluate(a.model, hist40, fut40, "A")
    sb, _ = replay_evaluate(b.model, hist40, fut40, "B")
    live = np.array(svc.recent_features)
    dr = drift_report(a.X_train_sample, live, FEATURES, a.model.score(a.X_train_sample[:3000]), a.model.score(live[-5000:]))
    return {
        "seed": seed,
        "A_offline_recall": a.metrics["recall"],
        "A_live_recall": sa["recall"],
        "A_live_precision": sa["precision"],
        "A_giftcard_recall": sa["recall_by_scenario"].get("gift_card_cashout"),
        "B_live_recall": sb["recall"],
        "B_live_precision": sb["precision"],
        "B_giftcard_recall": sb["recall_by_scenario"].get("gift_card_cashout"),
        "n_giftcard": sa["n_fraud_by_scenario"].get("gift_card_cashout"),
        "input_drift_alert": dr["retrain_recommended"],
        "score_psi": dr["score_psi"],
        "max_feature_psi": dr["top_drifted"][0]["psi"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    ap.add_argument("--users", type=int, default=3000)
    args = ap.parse_args()
    rows = []
    for s in args.seeds:
        rows.append(run(s, args.users))
        print(json.dumps(rows[-1]), flush=True)
    keys = [k for k in rows[0] if k != "seed" and isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)]
    print("\n| metric | " + " | ".join(f"seed {r['seed']}" for r in rows) + " | mean |")
    print("|---|" + "---|" * (len(rows) + 1))
    for k in keys:
        vals = [r[k] for r in rows]
        print(f"| {k} | " + " | ".join(f"{v:g}" for v in vals) + f" | {st.fmean(vals):.3f} |")
    print("| input_drift_alert | " + " | ".join(str(r["input_drift_alert"]) for r in rows) + " | |")
