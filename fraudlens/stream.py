"""Streaming pipeline: producer → `transactions` topic → scoring service → `alerts` topic + store.

Brokers
  InMemoryBroker  thread-safe queues; zero setup, used by tests, the demo and CI
  KafkaBroker     same interface on Apache Kafka via kafka-python (`pip install fraudlens[kafka]`,
                  `docker compose up kafka`). Not exercised by the automated tests.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Iterable

import numpy as np

from .features import FEATURES, FeatureStore
from .model import FraudModel
from .simulate import Transaction
from .store import Store


class InMemoryBroker:
    def __init__(self) -> None:
        self.topics: dict[str, queue.Queue] = {}
        self._lock = threading.Lock()

    def _q(self, topic: str) -> queue.Queue:
        with self._lock:
            return self.topics.setdefault(topic, queue.Queue())

    def publish(self, topic: str, message: dict) -> None:
        self._q(topic).put(message)

    def consume(self, topic: str, timeout: float = 0.5) -> dict | None:
        try:
            return self._q(topic).get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        pass


class KafkaBroker:  # pragma: no cover - requires a running Kafka cluster
    def __init__(self, bootstrap: str = "localhost:9092", group: str = "fraudlens-scorer") -> None:
        from kafka import KafkaConsumer, KafkaProducer

        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap, value_serializer=lambda v: json.dumps(v).encode(), linger_ms=5, acks="all"
        )
        self._consumers: dict[str, KafkaConsumer] = {}
        self._bootstrap, self._group = bootstrap, group
        self._factory = KafkaConsumer

    def publish(self, topic: str, message: dict) -> None:
        self._producer.send(topic, message, key=message.get("user_id", "").encode() or None)

    def consume(self, topic: str, timeout: float = 0.5) -> dict | None:
        if topic not in self._consumers:
            self._consumers[topic] = self._factory(
                topic,
                bootstrap_servers=self._bootstrap,
                group_id=self._group,
                auto_offset_reset="earliest",
                value_deserializer=lambda b: json.loads(b.decode()),
                enable_auto_commit=True,
            )
        batch = self._consumers[topic].poll(timeout_ms=int(timeout * 1000), max_records=1)
        for records in batch.values():
            for r in records:
                return r.value
        return None

    def close(self) -> None:
        self._producer.flush()
        for c in self._consumers.values():
            c.close()


# --------------------------------------------------------------------------- explanations

_REASONS: list[tuple[str, Callable[[dict], bool], str]] = [
    ("velocity", lambda f: f["txn_count_10m"] >= 3, "{txn_count_10m:.0f} transactions in the last 10 minutes"),
    ("amount", lambda f: f["amount_to_user_mean"] >= 4, "amount is {amount_to_user_mean:.1f}× this user's typical spend"),
    ("travel", lambda f: f["speed_kmh"] > 800 and f["km_from_last"] > 300, "impossible travel: {km_from_last:.0f} km since last purchase"),
    ("far", lambda f: f["km_from_home"] > 1500, "{km_from_home:.0f} km from home"),
    ("device", lambda f: f["is_new_device"] == 1, "new device"),
    ("merchant", lambda f: f["is_new_merchant"] == 1 and f["category_share_user"] < 0.05, "new merchant in an unusual category"),
    ("night", lambda f: f["is_night"] == 1, "night-time transaction"),
]


def reasons(feats: dict[str, float]) -> list[str]:
    """Human-readable alert reasons for analysts (rule-based explanations of the model's top signals)."""
    return [msg.format(**feats) for _, cond, msg in _REASONS if cond(feats)]


# --------------------------------------------------------------------------- services


class ScoringService:
    """Consumes transactions, computes online features, scores, persists, and publishes alerts."""

    def __init__(
        self,
        model: FraudModel,
        broker,
        store: Store,
        version: str = "dev",
        features: FeatureStore | None = None,
        in_topic: str = "transactions",
        out_topic: str = "alerts",
    ) -> None:
        self.model, self.broker, self.store, self.version = model, broker, store, version
        self.features = features or FeatureStore()
        self.in_topic, self.out_topic = in_topic, out_topic
        self.processed = 0
        self.recent_features: list[list[float]] = []  # rolling window for drift monitoring
        self._stop = threading.Event()

    def score(self, txn: Transaction) -> dict:
        """Score a single event (used by the HTTP API)."""
        return self.score_batch([txn])[0]

    def score_batch(self, txns: list[Transaction]) -> list[dict]:
        """Micro-batch scoring: features are computed sequentially (so each event still sees every earlier
        event, including those in the same batch), then the model scores the whole batch in one call."""
        start = time.perf_counter()
        feats = []
        for t in txns:
            feats.append(self.features.features(t))
            self.features.update(t, label=None)  # labels are unknown at scoring time in production
        X = np.array([[f[k] for k in FEATURES] for f in feats])
        scores = self.model.score(X)
        per_event_ms = (time.perf_counter() - start) * 1000 / len(txns)
        out = []
        for t, f, sc in zip(txns, feats, scores):
            is_alert = sc >= self.model.threshold
            rec = {
                "txn_id": t.txn_id,
                "ts": t.ts,
                "user_id": t.user_id,
                "amount": t.amount,
                "category": t.category,
                "city": t.city,
                "score": round(float(sc), 5),
                "is_alert": int(is_alert),
                "is_fraud": t.is_fraud,
                "scenario": t.scenario,
                "latency_ms": round(per_event_ms, 4),
                "model_version": self.version,
            }
            why = reasons(f) if is_alert else []
            self.store.save(rec, why)
            if is_alert:
                self.broker.publish(self.out_topic, {**rec, "reasons": why})
            out.append({**rec, "reasons": why})
        self.recent_features.extend(X.tolist())
        if len(self.recent_features) > 20_000:
            del self.recent_features[:5_000]
        self.processed += len(txns)
        return out

    def run(self, max_messages: int | None = None, idle_timeout: float | None = None, batch_size: int = 256, max_wait: float = 0.05) -> int:
        """Consume until stopped. Collect up to ``batch_size`` events or ``max_wait`` seconds per micro-batch."""
        idle_since = time.monotonic()
        while not self._stop.is_set():
            batch: list[Transaction] = []
            deadline = time.monotonic() + max_wait
            while len(batch) < batch_size and (max_messages is None or self.processed + len(batch) < max_messages):
                msg = self.broker.consume(self.in_topic, timeout=max(0.0, deadline - time.monotonic()) if batch else 0.2)
                if msg is None:
                    break
                batch.append(Transaction(**msg))
            if not batch:
                if idle_timeout is not None and time.monotonic() - idle_since > idle_timeout:
                    break
                continue
            idle_since = time.monotonic()
            self.score_batch(batch)
            if max_messages is not None and self.processed >= max_messages:
                break
        return self.processed

    def stop(self) -> None:
        self._stop.set()


def replay(
    broker, txns: Iterable[Transaction], rate: float | None = None, topic: str = "transactions", stop: threading.Event | None = None
) -> int:
    """Producer: publish transactions in time order, optionally throttled to ``rate`` events/second."""
    n = 0
    for t in txns:
        if stop is not None and stop.is_set():
            break
        broker.publish(topic, t.to_dict())
        n += 1
        if rate:
            time.sleep(1.0 / rate)
    return n


def warm_up(features: FeatureStore, history: Iterable[Transaction]) -> None:
    """Load user history into the online store before serving (as a production cache would hold it)."""
    for t in history:
        features.update(t, label=t.is_fraud)


def replay_evaluate(
    model: FraudModel, history: list[Transaction], future: list[Transaction], version: str = "eval"
) -> tuple[dict, ScoringService]:
    """Warm the feature store on ``history``, stream ``future`` through the scorer, and return live metrics
    (overall and per fraud scenario) computed from the stored outcomes."""
    features = FeatureStore()
    warm_up(features, history)
    svc = ScoringService(model, InMemoryBroker(), Store(), version=version, features=features)
    for i in range(0, len(future), 512):
        svc.score_batch(future[i : i + 512])
    svc.store.flush()
    s = svc.store.stats()
    by: dict[str, list[int]] = {}
    for scen, alert in svc.store.conn.execute("SELECT scenario, is_alert FROM scored WHERE is_fraud = 1"):
        by.setdefault(scen, []).append(alert)
    s["recall_by_scenario"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())}
    s["n_fraud_by_scenario"] = {k: len(v) for k, v in sorted(by.items())}
    return s, svc
