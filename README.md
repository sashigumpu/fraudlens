# FraudLens — Real-Time Fraud Detection

A streaming fraud-detection system. Transactions flow through a broker into a scoring service that
computes **behavioural features online** (velocity, spend anomalies, impossible travel, new
device/merchant) and scores them with a **gradient-boosted model** in about half a millisecond. Alerts
come with human-readable reasons on a **live dashboard**. Around the model sits the operational
side: a **versioned model registry** with champion/challenger promotion, **drift monitoring**, and
**performance monitoring** using labels that arrive later.

![FraudLens live dashboard](docs/dashboard.png)

```
 producer ──► [transactions topic] ──► scoring service ────────────► [alerts topic]
 (replay /      in-memory or Kafka      │  online feature store             │
  live feed)                            │  (same code as training)          ▼
                                        │  GBM score + threshold         dashboard / API
                                        ▼                                   ▲
                                  SQLite store ─────────────────────────────┘
                                        │
             registry (versions, metrics, reference data) ◄── train ◄── history
                                        │
                     monitor: input drift (PSI) + live recall vs. offline recall ──► retrain
```

## Key results

All results come from the built-in simulator (see [Why synthetic data](#why-synthetic-data)), with
3,000 users, about 204k transactions and roughly 0.3% fraud. They are reproducible with the commands shown.

### Model vs. baselines — `fraudlens train`

Time-based split (train → validation → test in time order). Metrics are on the untouched final 15%
of the timeline.

| Model | PR-AUC | ROC-AUC | Recall | Precision | Fraud ₹ caught | Alerts / 1k txns |
|---|---|---|---|---|---|---|
| **Gradient-boosted trees** | **0.908** | 0.998 | **0.905** | 0.598 | **93.8%** | 4.1 |
| Logistic regression | 0.529 | 0.980 | 0.333 | 0.651 | 51.4% | 1.4 |
| Hand-written rules | 0.132 | 0.781 | 0.107 | 0.818 | 34.8% | 0.4 |

Recall by fraud type (GBM): account takeover 100%, card testing 97%, stolen card 78%, merchant scam 25%.
The merchant scam is a single, slightly larger charge from a merchant the user hasn't used before. It is the
hardest pattern and stays a known weak spot.

### Serving performance — `fraudlens latency`, `fraudlens monitor`

| | |
|---|---|
| Single event (features + score), p50 / p95 / p99 | 0.40 / 0.52 / 0.68 ms |
| Stream throughput with micro-batching (one thread) | ~35,000 events/s |

### Concept drift: the most important lesson — `python scripts/drift_experiment.py`

From day 30, a **new fraud pattern** appears: gift-card cash-outs on the victim's own device and at
home, with moderate amounts. Model A was trained before it existed. Model B was retrained through day 39.
Both are evaluated by streaming the **same unseen days 40–44**. Averages over 3 seeds:

| | Model A (stale) | Model B (retrained) |
|---|---|---|
| Live recall (all fraud) | 0.27 (offline it scored 0.90) | **0.98** |
| Gift-card fraud recall | 0.04 | **1.00** |
| Live precision | 0.76 | 0.93 |
| **Input-drift alarm (PSI)** | **never fired** (max feature PSI 0.08) | — |

The new attack is under 1% of traffic, so it **barely changes the overall feature distributions**.
Input-drift monitoring stays green while the model misses 96% of the new fraud. Only **performance
monitoring on labels that arrive later** (chargebacks) catches it. `fraudlens monitor` therefore reports both
signals and recommends retraining when live recall falls more than 15 points below offline recall.

## Design decisions (each one tested or measured)

- **Training/serving parity.** One `FeatureStore` class builds training features (by replaying history)
  and serving features (one event at a time). A test asserts the two produce identical numbers.
- **Point-in-time features.** Each transaction's features use only state from *before* it, so there's no leakage.
- **Time-based splits, never random ones.** A random split would let the model learn from the future.
- **PR-AUC, not accuracy.** With 99.7% legitimate traffic, "flag nothing" scores 99.7% accuracy.
- **Threshold chosen for alert quality.** It is picked on validation data for a target precision, then frozen.
- **IsolationForest is off by default.** Adding its anomaly score as a feature *lowered* PR-AUC on both
  seeds tested (0.908 → 0.883 and 0.963 → 0.947) and made single-event scoring ~13× slower (6.8 ms vs 0.5 ms).
  It is still available with `--iso`.
- **Refit on train + validation** after choosing the threshold, because new fraud patterns cluster in the most
  recent data. The drift experiment shows why this matters.
- **Champion/challenger uses the same test data.** A new model is promoted only if it beats production
  on the *same* held-out period. Comparing metrics from different periods would be misleading.
- **Drift monitoring skips features that drift by design:** running totals (`user_txn_count`) and
  time-of-day features (`hour`). A live window shorter than a day always looks "drifted" on those.
  Both false alarms were found on the dashboard and fixed.
- **Micro-batching** (up to 256 events or 50 ms) raised stream throughput from ~140 to ~35,000 events/s.
  Features are still computed in order, and a test checks that batch scores equal one-at-a-time scores.
- **Explainable alerts.** Each alert lists the triggered signals ("7 transactions in 10 minutes",
  "6.1× typical spend", "impossible travel: 1,150 km") so analysts can triage quickly.

## Quick start

```bash
git clone https://github.com/sashigumpu/fraudlens.git && cd fraudlens
pip install -e ".[dev]"

fraudlens train                 # simulate, train, compare with baselines, register v0001 → production
fraudlens serve                 # live dashboard at http://127.0.0.1:8000 (streams days 30–39)
fraudlens serve --drift         # same, with the new fraud pattern injected
fraudlens monitor --drift       # replay as fast as possible; print live metrics, drift and performance alerts
fraudlens latency               # single-event latency benchmark
fraudlens models                # registry listing
python scripts/drift_experiment.py --seeds 7 11 23
```

Docker:

```bash
docker compose up                       # in-memory broker, dashboard on :8000
docker compose --profile kafka up       # adds Apache Kafka + a Kafka-backed scorer on :8001
```

### API

| Method | Path | |
|---|---|---|
| `POST` | `/api/score` | score one transaction (JSON) → score, decision, reasons |
| `GET` | `/api/stats` | KPIs, latency percentiles, hourly timeline, score histogram |
| `GET` | `/api/alerts?limit=50` | latest alerts with reasons |
| `GET` | `/api/drift` | PSI of live features vs. the training reference |
| `GET` | `/api/model` | production model metadata |

## Features used

Amount and log-amount · amount z-score and ratio to the user's typical spend · count of transactions
in the last 10 min / 1 h / 24 h · amount in the last hour · distinct merchants in the last hour ·
time since last transaction · distance from the last transaction and from home · implied travel speed ·
new merchant · new device · card present · hour and night flag · user's share of spending in this category ·
smoothed fraud rate for the category · merchant category.

## Why synthetic data

Real transaction data is private. The best-known public set (Kaggle credit-card fraud) contains
anonymised PCA components with **no user IDs, merchants, devices or locations**, so the behavioural,
per-user streaming features that matter most in practice can't be built from it. The simulator
generates realistic raw events with known labels, and it deliberately includes hard cases:
legitimate users travel, make occasional big purchases and switch devices, and one fraud pattern
(merchant scam) is designed to be subtle. **Expect lower numbers on real data**; the comparisons and
lessons above are what carry over.

## Known limitations

- **Threshold calibration after refit.** The threshold is chosen *before* refitting on train + validation, and
  refitting shifts the score distribution. On seed 7, test precision was 0.60 against an 0.80 target (0.82 on seed 11).
  The proper fix is to pick the threshold from cross-validated (out-of-fold) predictions, or to recalibrate on a
  recent holdout.
- **Label timing.** In training, the category fraud-rate feature uses labels as soon as each event has
  been processed. In production, chargebacks arrive weeks later.
- **Kafka.** `KafkaBroker` implements the same interface as the in-memory broker and is wired into `serve`
  and Docker Compose, but the automated tests only use the in-memory broker.
- **Storage.** Single-node SQLite with portable SQL. A production deployment would use PostgreSQL and a
  shared online feature store (e.g. Redis).

## Project layout

```
fraudlens/
  simulate.py    transaction world with labelled fraud scenarios (+ drift scenario)
  features.py    online feature store (shared by training and serving)
  model.py       GBM / logistic / rules, time split, threshold selection, refit, metrics
  registry.py    versioned models + metadata + reference data, champion/challenger
  drift.py       PSI drift reports
  stream.py      in-memory & Kafka brokers, micro-batch scoring service, replay, evaluation
  store.py       SQLite persistence and KPIs
  server.py      JSON API ·  dashboard.html  live dashboard (no external JS)
  cli.py         simulate · train · serve · monitor · models · latency
scripts/drift_experiment.py   multi-seed concept-drift study
tests/                        17 tests (parity, leakage, registry, streaming, API, CLI)
```

## Tech stack

Python · scikit-learn (HistGradientBoosting, LogisticRegression, IsolationForest) · NumPy ·
optional XGBoost · Apache Kafka (kafka-python) · SQLite · Docker / Compose · GitHub Actions.

## License

MIT
