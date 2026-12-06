"""fraudlens CLI: simulate · train · serve · monitor · models · latency"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .features import FEATURES, FeatureStore, build_matrix
from .model import evaluate_scores, train
from .registry import ModelRegistry
from .simulate import Transaction, simulate
from .store import Store
from .stream import InMemoryBroker, ScoringService, replay, warm_up

DAY = 86_400.0


def world(args, drift: bool = False) -> list[Transaction]:
    """A deterministic simulated world; training uses days < cutoff, serving replays days ≥ cutoff."""
    return simulate(
        n_users=args.users, days=args.days, fraud_users=args.fraud_users, seed=args.seed, drift_after_day=args.drift_day if drift else None
    )


def split_at(txns: list[Transaction], day: int) -> tuple[list[Transaction], list[Transaction]]:
    cut = txns[0].ts - (txns[0].ts % DAY) + day * DAY if txns else 0
    i = next((k for k, t in enumerate(txns) if t.ts >= cut), len(txns))
    return txns[:i], txns[i:]


def _world_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--users", type=int, default=3000)
    p.add_argument("--days", type=int, default=40)
    p.add_argument("--cutoff-day", type=int, default=30, help="train on days before this; serve/monitor days after")
    p.add_argument("--fraud-users", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--drift-day", type=int, default=30, help="with --drift: day the new fraud pattern starts")
    p.add_argument("--registry", default="models")


def fmt_metrics(name: str, m: dict) -> str:
    return (
        f"{name:<22} PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  precision {m['precision']:.3f}  "
        f"recall {m['recall']:.3f}  fraud ₹ caught {m['fraud_amount_caught_pct']:.1f}%  alerts/1k {m['alerts_per_1k']:.2f}"
    )


def cmd_train(args) -> int:
    txns = world(args, drift=args.drift)
    history, _ = split_at(txns, args.cutoff_day)
    print(f"training on {len(history):,} transactions (days 0–{args.cutoff_day - 1}), time-based split 70/15/15", file=sys.stderr)
    rep = train(history, kind=args.model, target_precision=args.target_precision, use_iso=args.iso)
    print(fmt_metrics(f"{args.model} (+iforest)" if args.iso else args.model, rep.metrics))
    for name, m in rep.baselines.items():
        print(fmt_metrics(name, m))
    print("recall by scenario:", json.dumps(rep.metrics["recall_by_scenario"]))

    reg = ModelRegistry(args.registry)
    world_cfg = {k: getattr(args, k) for k in ("users", "days", "cutoff_day", "fraud_users", "seed")}
    version = reg.register(
        rep.model,
        rep.metrics,
        {"baselines": rep.baselines, "data": rep.data, "world": world_cfg, "train_seconds": round(rep.train_seconds, 2)},
        reference=rep.X_train_sample,
    )
    champion = reg.production()
    if champion is None:
        reg.promote(version)
        print(f"registered {version} → production (first model)")
    else:
        # champion/challenger on the SAME held-out data
        old, _ = reg.load(champion)
        old_m = evaluate_scores(rep.y_test, old.score(rep.X_test), old.threshold, rep.amounts_test)
        print(fmt_metrics(f"champion {champion}", old_m))
        if rep.metrics["pr_auc"] > old_m["pr_auc"] + args.min_gain:
            reg.promote(version)
            print(f"registered {version} → production (PR-AUC {old_m['pr_auc']:.3f} → {rep.metrics['pr_auc']:.3f})")
        else:
            print(f"registered {version} as challenger; {champion} stays in production")
    if args.report:
        Path(args.report).write_text(
            json.dumps({"version": version, "metrics": rep.metrics, "baselines": rep.baselines, "data": rep.data}, indent=2)
        )
    return 0


def _service(args, drift: bool) -> tuple[ScoringService, dict, list[Transaction]]:
    reg = ModelRegistry(args.registry)
    model, meta = reg.load()
    txns = world(args, drift=drift)
    history, future = split_at(txns, args.cutoff_day)
    features = FeatureStore()
    warm_up(features, history)
    if getattr(args, "broker", "memory") == "kafka":
        from .stream import KafkaBroker

        broker = KafkaBroker(args.bootstrap)
    else:
        broker = InMemoryBroker()
    svc = ScoringService(model, broker, Store(args.db), version=meta["version"], features=features)
    return svc, meta, future


def cmd_serve(args) -> int:
    from .server import make_server

    svc, meta, future = _service(args, args.drift)
    server = make_server(svc, meta, ModelRegistry(args.registry).reference(), args.host, args.port)
    stop = threading.Event()
    threading.Thread(target=replay, args=(svc.broker, future, args.rate), kwargs={"stop": stop}, daemon=True).start()
    threading.Thread(target=svc.run, daemon=True).start()
    print(
        f"FraudLens dashboard → http://{args.host}:{args.port}  (model {meta['version']}, streaming {len(future):,} "
        f"transactions at {args.rate}/s{', with drift' if args.drift else ''})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        svc.stop()
    return 0


def cmd_monitor(args) -> int:
    """Replay the unseen future period through the streaming scorer, then report live performance + drift."""
    from .drift import drift_report

    svc, meta, future = _service(args, args.drift)
    n = replay(svc.broker, future)
    start = time.perf_counter()
    svc.run(max_messages=n)
    secs = time.perf_counter() - start
    s = svc.store.stats()
    ref = ModelRegistry(args.registry).reference()
    live = np.array(svc.recent_features)
    rep = drift_report(ref, live, FEATURES, svc.model.score(ref[:3000]), svc.model.score(live[-5000:]))
    by_scen: dict[str, list[int]] = {}
    for a in svc.store.conn.execute("SELECT scenario, is_alert FROM scored WHERE is_fraud = 1"):
        by_scen.setdefault(a[0], []).append(a[1])
    # Performance monitoring with delayed labels (chargebacks): compare live recall/precision with the
    # model's offline test metrics. This catches new fraud patterns that input-drift metrics miss.
    expected = meta["metrics"]
    perf_drop = (expected["recall"] - (s["recall"] or 0)) if s["recall"] is not None else 0.0
    perf_alert = perf_drop > args.max_recall_drop
    out = {
        "model": meta["version"],
        "period": f"days {args.cutoff_day}–{args.days - 1}",
        "drift_injected": args.drift,
        "transactions": s["transactions"],
        "throughput_per_s": round(n / secs),
        "latency_ms_p50": s["latency_ms_p50"],
        "latency_ms_p95": s["latency_ms_p95"],
        "alerts": s["alerts"],
        "precision": s["precision"],
        "recall": s["recall"],
        "fraud_amount_caught_pct": round(100 * s["fraud_amount_caught"] / s["fraud_amount"], 1) if s["fraud_amount"] else None,
        "recall_by_scenario": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_scen.items())},
        "offline_recall": expected["recall"],
        "recall_drop": round(perf_drop, 3),
        "performance_alert": perf_alert,
        "score_psi": rep["score_psi"],
        "top_drifted": rep["top_drifted"][:5],
        "input_drift_alert": rep["retrain_recommended"],
        "retrain_recommended": rep["retrain_recommended"] or perf_alert,
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_models(args) -> int:
    reg = ModelRegistry(args.registry)
    if args.promote:
        reg.promote(args.promote)
    prod = reg.production()
    for v in reg.versions():
        m = reg.metadata(v)
        mark = "★ production" if v == prod else ""
        print(
            f"{v}  {m['created_at']}  {m['kind']:<4} PR-AUC {m['metrics']['pr_auc']:.3f}  recall {m['metrics']['recall']:.3f}  "
            f"precision {m['metrics']['precision']:.3f}  {mark}"
        )
    return 0


def cmd_latency(args) -> int:
    reg = ModelRegistry(args.registry)
    model, _ = reg.load()
    txns = world(args)
    history, future = split_at(txns, args.cutoff_day)
    fs = FeatureStore()
    warm_up(fs, history)
    lat = []
    for t in future[: args.n]:
        s = time.perf_counter()
        model.score_one(fs.process(t))
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()
    print(
        json.dumps(
            {
                "events": len(lat),
                "p50_ms": round(lat[len(lat) // 2], 3),
                "p95_ms": round(lat[int(0.95 * len(lat))], 3),
                "p99_ms": round(lat[int(0.99 * len(lat))], 3),
                "events_per_s_single_thread": round(1000 / np.mean(lat)),
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fraudlens", description="Real-time fraud detection")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("simulate", help="write simulated transactions to JSONL")
    _world_opts(p)
    p.add_argument("-o", "--output", default="transactions.jsonl")
    p.add_argument("--drift", action="store_true")

    p = sub.add_parser("train", help="train, evaluate vs baselines, register, champion/challenger promote")
    _world_opts(p)
    p.add_argument("--model", default="hgb", choices=["hgb", "xgb", "logreg"])
    p.add_argument("--target-precision", type=float, default=0.8)
    p.add_argument("--iso", action="store_true", help="add the IsolationForest anomaly-score feature (off: see ablation)")
    p.add_argument("--drift", action="store_true", help="include the drifted fraud pattern in the world")
    p.add_argument("--min-gain", type=float, default=0.0)
    p.add_argument("--report", help="write metrics JSON")

    p = sub.add_parser("serve", help="stream the future period through the scorer with a live dashboard")
    _world_opts(p)
    p.add_argument("--rate", type=float, default=150, help="events per second")
    p.add_argument("--drift", action="store_true", help="inject a new fraud pattern in the streamed period")
    p.add_argument("--db", default=":memory:")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--broker", default="memory", choices=["memory", "kafka"])
    p.add_argument("--bootstrap", default="localhost:9092", help="Kafka bootstrap servers (with --broker kafka)")

    p = sub.add_parser("monitor", help="replay the future period as fast as possible; report live metrics and drift")
    _world_opts(p)
    p.add_argument("--drift", action="store_true")
    p.add_argument("--max-recall-drop", type=float, default=0.15, help="performance alert threshold (absolute)")
    p.add_argument("--db", default=":memory:")

    p = sub.add_parser("models", help="list registered models")
    p.add_argument("--registry", default="models")
    p.add_argument("--promote", help="manually promote a version to production")

    p = sub.add_parser("latency", help="benchmark single-event feature + scoring latency")
    _world_opts(p)
    p.add_argument("-n", type=int, default=5000)

    args = ap.parse_args(argv)
    if args.cmd == "simulate":
        with open(args.output, "w") as fh:
            for t in world(args, args.drift):
                fh.write(json.dumps(t.to_dict()) + "\n")
        print(f"wrote {args.output}")
        return 0
    return {"train": cmd_train, "serve": cmd_serve, "monitor": cmd_monitor, "models": cmd_models, "latency": cmd_latency}[args.cmd](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

__all__ = ["main", "build_matrix"]
