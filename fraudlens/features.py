"""Online feature store — the SAME code path builds training features (by replaying history in time
order) and serving features (one event at a time), so training and production never disagree.

Point-in-time correctness: every feature for a transaction is computed from state *before* that
transaction is applied, so the model never sees the future (no label or data leakage).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .simulate import CATEGORIES, Transaction, haversine_km

FEATURES = [
    "amount",
    "log_amount",
    "hour",
    "is_night",
    "card_present",
    "user_txn_count",
    "amount_zscore",
    "amount_to_user_mean",
    "txn_count_10m",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_1h",
    "distinct_merchants_1h",
    "secs_since_last",
    "km_from_last",
    "speed_kmh",
    "km_from_home",
    "is_new_merchant",
    "is_new_device",
    "category_fraud_rate",
    "category_share_user",
    *[f"cat_{c}" for c in CATEGORIES],
]


# Features that grow with time by construction (running counts / priors). PSI against a training
# snapshot always flags them, so drift monitoring skips them — a classic false alarm.
CUMULATIVE = {"user_txn_count", "category_fraud_rate"}
# Time-of-day features follow a daily cycle: a live window shorter than 24h always "drifts" from a
# training set that covers whole days. Monitor them only over full-day windows.
SEASONAL = {"hour", "is_night"}
DRIFT_SKIP = CUMULATIVE | SEASONAL
MONITORED = [f for f in FEATURES if f not in DRIFT_SKIP]


@dataclass
class UserState:
    n: int = 0
    mean: float = 0.0  # Welford running mean/variance of log-amount
    m2: float = 0.0
    last_ts: float | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    home_lat: float | None = None
    home_lon: float | None = None
    merchants: set[str] = field(default_factory=set)
    devices: set[str] = field(default_factory=set)
    categories: dict[str, int] = field(default_factory=dict)
    recent: deque = field(default_factory=deque)  # (ts, amount, merchant) within 24h


class FeatureStore:
    def __init__(self) -> None:
        self.users: dict[str, UserState] = {}
        # category-level fraud prior learned only from *labelled past* events (smoothed)
        self.cat_seen: dict[str, int] = {}
        self.cat_fraud: dict[str, int] = {}

    def features(self, t: Transaction) -> dict[str, float]:
        """Features for ``t`` from state strictly before ``t``. Does not mutate state."""
        s = self.users.get(t.user_id) or UserState()
        log_amt = math.log1p(t.amount)
        std = math.sqrt(s.m2 / (s.n - 1)) if s.n > 1 else 0.0
        hour = (t.ts % 86_400) / 3600.0
        recent = [r for r in s.recent if t.ts - r[0] <= 86_400]
        in_1h = [r for r in recent if t.ts - r[0] <= 3600]
        in_10m = [r for r in in_1h if t.ts - r[0] <= 600]
        secs = t.ts - s.last_ts if s.last_ts is not None else 30 * 86_400.0
        km_last = haversine_km(s.last_lat, s.last_lon, t.lat, t.lon) if s.last_lat is not None else 0.0
        km_home = haversine_km(s.home_lat, s.home_lon, t.lat, t.lon) if s.home_lat is not None else 0.0
        seen = self.cat_seen.get(t.category, 0)
        f = {
            "amount": t.amount,
            "log_amount": log_amt,
            "hour": hour,
            "is_night": float(hour < 5 or hour >= 23),
            "card_present": float(t.card_present),
            "user_txn_count": float(s.n),
            "amount_zscore": (log_amt - s.mean) / std if std > 0 else 0.0,
            "amount_to_user_mean": t.amount / math.expm1(s.mean) if s.n and s.mean > 0 else 1.0,
            "txn_count_10m": float(len(in_10m)),
            "txn_count_1h": float(len(in_1h)),
            "txn_count_24h": float(len(recent)),
            "amount_sum_1h": float(sum(r[1] for r in in_1h)),
            "distinct_merchants_1h": float(len({r[2] for r in in_1h})),
            "secs_since_last": float(secs),
            "km_from_last": km_last,
            "speed_kmh": km_last / max(secs / 3600.0, 1 / 60),  # impossible-travel signal
            "km_from_home": km_home,
            "is_new_merchant": float(s.n > 0 and t.merchant_id not in s.merchants),
            "is_new_device": float(s.n > 0 and t.device_id not in s.devices),
            "category_fraud_rate": (self.cat_fraud.get(t.category, 0) + 1) / (seen + 100),
            "category_share_user": s.categories.get(t.category, 0) / s.n if s.n else 0.0,
        }
        for c in CATEGORIES:
            f[f"cat_{c}"] = float(t.category == c)
        return f

    def update(self, t: Transaction, label: int | None = None) -> None:
        """Apply ``t`` to the state. ``label`` (if known, e.g. from a chargeback) updates category priors."""
        s = self.users.setdefault(t.user_id, UserState())
        x = math.log1p(t.amount)
        s.n += 1
        delta = x - s.mean
        s.mean += delta / s.n
        s.m2 += delta * (x - s.mean)
        s.last_ts, s.last_lat, s.last_lon = t.ts, t.lat, t.lon
        if s.home_lat is None or s.n <= 5:  # home ≈ centroid of first few transactions
            s.home_lat = t.lat if s.home_lat is None else s.home_lat + (t.lat - s.home_lat) / s.n
            s.home_lon = t.lon if s.home_lon is None else s.home_lon + (t.lon - s.home_lon) / s.n
        s.merchants.add(t.merchant_id)
        s.devices.add(t.device_id)
        s.categories[t.category] = s.categories.get(t.category, 0) + 1
        s.recent.append((t.ts, t.amount, t.merchant_id))
        while s.recent and t.ts - s.recent[0][0] > 86_400:
            s.recent.popleft()
        if label is not None:
            self.cat_seen[t.category] = self.cat_seen.get(t.category, 0) + 1
            self.cat_fraud[t.category] = self.cat_fraud.get(t.category, 0) + int(label)

    def process(self, t: Transaction, label: int | None = None) -> dict[str, float]:
        f = self.features(t)
        self.update(t, label)
        return f


def build_matrix(txns: list[Transaction], store: FeatureStore | None = None, use_labels: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Replay transactions in time order through the feature store (training path).

    Labels feed the category prior only *after* each event is featurised. (In production labels
    arrive late via chargebacks; this is a mild simplification, documented in the README.)
    """
    store = store or FeatureStore()
    X = np.empty((len(txns), len(FEATURES)), dtype=np.float64)
    y = np.empty(len(txns), dtype=np.int8)
    for i, t in enumerate(txns):
        f = store.process(t, t.is_fraud if use_labels else None)
        X[i] = [f[k] for k in FEATURES]
        y[i] = t.is_fraud
    return X, y
