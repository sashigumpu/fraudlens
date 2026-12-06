"""Synthetic card-transaction generator with labelled fraud scenarios.

Real fraud data is private, and public sets (e.g. the Kaggle credit-card set) are pre-anonymised PCA
features with no user/time/location structure, so streaming features can't be built from them. This
simulator produces realistic *raw* events with known ground truth, deliberately including hard cases:
legitimate users travel, make occasional large purchases and shop at new merchants; fraud doesn't
always look extreme.

Scenarios
  card_testing     burst of small charges at several merchants within minutes
  account_takeover new device, often far from home, high amount, frequently at night
  stolen_card      card-present spending spree at unusual merchants, amounts moderately elevated
  merchant_scam    single elevated "subscription"-style charge at a merchant the user never used (subtle)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

CATEGORIES = [
    "grocery",
    "restaurant",
    "fuel",
    "online_retail",
    "electronics",
    "travel",
    "entertainment",
    "pharmacy",
    "jewelry",
    "gift_cards",
]
CITIES = {  # name: (lat, lon)
    "Mumbai": (19.08, 72.88),
    "Delhi": (28.61, 77.21),
    "Bengaluru": (12.97, 77.59),
    "Chennai": (13.08, 80.27),
    "Hyderabad": (17.39, 78.49),
    "Pune": (18.52, 73.86),
    "Kolkata": (22.57, 88.36),
    "Jaipur": (26.91, 75.79),
    "Dubai": (25.20, 55.27),
    "Singapore": (1.35, 103.82),
    "London": (51.51, -0.13),
    "Lagos": (6.52, 3.38),
}
HOME_CITIES = list(CITIES)[:8]
FOREIGN = list(CITIES)[8:]


@dataclass
class Transaction:
    txn_id: str
    ts: float  # unix seconds
    user_id: str
    amount: float
    merchant_id: str
    category: str
    city: str
    lat: float
    lon: float
    device_id: str
    card_present: bool
    is_fraud: int = 0
    scenario: str = "legit"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class User:
    user_id: str
    home: str
    spend_mu: float
    spend_sigma: float
    rate_per_day: float
    devices: list[str]
    fav_merchants: list[str]
    active_hours: tuple[int, int]


def _jitter(rng, lat, lon, km=8.0):
    return lat + rng.normal(0, km / 111), lon + rng.normal(0, km / 111)


def simulate(
    n_users: int = 1500,
    days: int = 30,
    fraud_users: float = 0.04,
    seed: int = 7,
    start_ts: float = 1_767_225_600.0,
    drift_after_day: int | None = None,
) -> list[Transaction]:
    """Generate transactions sorted by time.

    ``drift_after_day``: from that day on, a new fraud pattern (gift-card cash-out with small amounts)
    dominates — used to demonstrate drift monitoring and retraining.
    """
    rng = np.random.default_rng(seed)
    merchants = {c: [f"m_{c}_{i}" for i in range(40)] for c in CATEGORIES}
    users: list[User] = []
    for i in range(n_users):
        start = int(rng.integers(6, 12))
        users.append(
            User(
                user_id=f"u{i:05d}",
                home=str(rng.choice(HOME_CITIES)),
                spend_mu=float(rng.normal(6.4, 0.7)),  # ≈ ₹600 median, varies by user
                spend_sigma=float(rng.uniform(0.5, 1.0)),
                rate_per_day=float(rng.gamma(2.0, 1.0)) + 0.3,
                devices=[f"d{i:05d}_{k}" for k in range(int(rng.integers(1, 3)))],
                fav_merchants=[str(rng.choice(merchants[str(rng.choice(CATEGORIES[:4]))])) for _ in range(6)],
                active_hours=(start, start + int(rng.integers(10, 15))),
            )
        )

    txns: list[Transaction] = []
    counter = 0

    def add(**kw) -> None:
        nonlocal counter
        counter += 1
        txns.append(Transaction(txn_id=f"t{counter:08d}", **kw))

    day_s = 86_400.0
    for u in users:
        hlat, hlon = CITIES[u.home]
        travel_day = int(rng.integers(0, days)) if rng.random() < 0.15 else -1  # some users legitimately travel
        travel_city = str(rng.choice(FOREIGN + HOME_CITIES))
        for d in range(days):
            for _ in range(rng.poisson(u.rate_per_day)):
                hour = rng.uniform(*u.active_hours) if rng.random() < 0.9 else rng.uniform(0, 24)
                ts = start_ts + d * day_s + (hour % 24) * 3600
                traveling = travel_day >= 0 and travel_day <= d < travel_day + 4
                city = travel_city if traveling else u.home
                lat, lon = _jitter(rng, *CITIES[city])
                if rng.random() < 0.7:
                    merchant = str(rng.choice(u.fav_merchants))
                    cat = merchant.split("_")[1]
                else:
                    cat = str(rng.choice(CATEGORIES[:8], p=[0.25, 0.2, 0.12, 0.18, 0.06, 0.06, 0.08, 0.05]))
                    merchant = str(rng.choice(merchants[cat]))
                amount = float(np.exp(rng.normal(u.spend_mu, u.spend_sigma)))
                if rng.random() < 0.01:  # occasional legitimate big purchase
                    amount *= rng.uniform(5, 15)
                device = str(rng.choice(u.devices)) if rng.random() > 0.02 else f"dnew_{u.user_id}_{d}"
                add(
                    ts=ts,
                    user_id=u.user_id,
                    amount=round(amount, 2),
                    merchant_id=merchant,
                    category=cat,
                    city=city,
                    lat=lat,
                    lon=lon,
                    device_id=device,
                    card_present=bool(rng.random() < 0.55),
                )

    # ---- inject fraud ----------------------------------------------------
    victims = rng.choice(len(users), size=max(1, int(n_users * fraud_users)), replace=False)
    for vi in victims:
        u = users[int(vi)]
        d = int(rng.integers(3, days))  # after some history exists
        late = drift_after_day is not None and d >= drift_after_day
        scenario = (
            "gift_card_cashout"
            if late and rng.random() < 0.7
            else str(rng.choice(["card_testing", "account_takeover", "stolen_card", "merchant_scam"], p=[0.3, 0.3, 0.25, 0.15]))
        )
        t0 = start_ts + d * day_s + rng.uniform(0, 24) * 3600
        hlat, hlon = CITIES[u.home]
        if scenario == "card_testing":
            dev = f"dfraud_{u.user_id}"
            for k in range(int(rng.integers(4, 9))):
                cat = str(rng.choice(["online_retail", "entertainment", "gift_cards"]))
                add(
                    ts=t0 + k * rng.uniform(20, 240),
                    user_id=u.user_id,
                    amount=round(float(rng.uniform(1, 60)), 2),
                    merchant_id=str(rng.choice(merchants[cat])),
                    category=cat,
                    city=u.home,
                    lat=hlat,
                    lon=hlon,
                    device_id=dev,
                    card_present=False,
                    is_fraud=1,
                    scenario=scenario,
                )
        elif scenario == "account_takeover":
            city = str(rng.choice(FOREIGN)) if rng.random() < 0.6 else u.home
            lat, lon = _jitter(rng, *CITIES[city])
            if rng.random() < 0.5:
                t0 = start_ts + d * day_s + rng.uniform(0, 5) * 3600
            for k in range(int(rng.integers(1, 4))):
                cat = str(rng.choice(["electronics", "jewelry", "travel", "online_retail"]))
                add(
                    ts=t0 + k * rng.uniform(300, 1800),
                    user_id=u.user_id,
                    amount=round(float(np.exp(u.spend_mu) * rng.uniform(4, 25)), 2),
                    merchant_id=str(rng.choice(merchants[cat])),
                    category=cat,
                    city=city,
                    lat=lat,
                    lon=lon,
                    device_id=f"dato_{u.user_id}",
                    card_present=False,
                    is_fraud=1,
                    scenario=scenario,
                )
        elif scenario == "stolen_card":
            city = str(rng.choice(HOME_CITIES))
            for k in range(int(rng.integers(2, 6))):
                lat, lon = _jitter(rng, *CITIES[city])
                cat = str(rng.choice(["electronics", "jewelry", "fuel", "grocery"]))
                add(
                    ts=t0 + k * rng.uniform(600, 3600),
                    user_id=u.user_id,
                    amount=round(float(np.exp(u.spend_mu) * rng.uniform(1.5, 8)), 2),
                    merchant_id=str(rng.choice(merchants[cat])),
                    category=cat,
                    city=city,
                    lat=lat,
                    lon=lon,
                    device_id=str(rng.choice(u.devices)),
                    card_present=True,
                    is_fraud=1,
                    scenario=scenario,
                )
        elif scenario == "merchant_scam":
            lat, lon = _jitter(rng, hlat, hlon)
            add(
                ts=t0,
                user_id=u.user_id,
                amount=round(float(np.exp(u.spend_mu) * rng.uniform(1.2, 3.5)), 2),
                merchant_id=f"m_scam_{int(rng.integers(0, 5))}",
                category="online_retail",
                city=u.home,
                lat=lat,
                lon=lon,
                device_id=str(rng.choice(u.devices)),
                card_present=False,
                is_fraud=1,
                scenario=scenario,
            )
        else:  # gift_card_cashout (drift scenario): many mid-size gift-card buys on the user's own device
            for k in range(int(rng.integers(3, 7))):
                lat, lon = _jitter(rng, hlat, hlon)
                add(
                    ts=t0 + k * rng.uniform(60, 900),
                    user_id=u.user_id,
                    amount=round(float(np.exp(u.spend_mu) * rng.uniform(0.8, 2.0)), 2),
                    merchant_id=str(rng.choice(merchants["gift_cards"])),
                    category="gift_cards",
                    city=u.home,
                    lat=lat,
                    lon=lon,
                    device_id=str(rng.choice(u.devices)),
                    card_present=False,
                    is_fraud=1,
                    scenario=scenario,
                )

    txns.sort(key=lambda t: t.ts)
    return txns


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))
