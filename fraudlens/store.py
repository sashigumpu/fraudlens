"""Persistence for scored transactions and alerts (SQLite, standard library).

The schema is plain SQL so it can move to PostgreSQL unchanged; SQLite keeps the project runnable
with zero infrastructure.
"""

from __future__ import annotations

import json
import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS scored (
    txn_id TEXT PRIMARY KEY, ts REAL, user_id TEXT, amount REAL, category TEXT, city TEXT,
    score REAL, is_alert INTEGER, is_fraud INTEGER, scenario TEXT, latency_ms REAL, model_version TEXT
);
CREATE INDEX IF NOT EXISTS scored_ts ON scored(ts);
CREATE TABLE IF NOT EXISTS alerts (
    txn_id TEXT PRIMARY KEY, ts REAL, user_id TEXT, amount REAL, score REAL, reasons TEXT, status TEXT DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS alerts_ts ON alerts(ts);
"""


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self._pending = 0
        with self.lock:
            self.conn.executescript(SCHEMA)

    def save(self, rec: dict, reasons: list[str] | None = None) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO scored VALUES (:txn_id,:ts,:user_id,:amount,:category,:city,:score,:is_alert,"
                ":is_fraud,:scenario,:latency_ms,:model_version)",
                rec,
            )
            if rec["is_alert"]:
                self.conn.execute(
                    "INSERT OR REPLACE INTO alerts (txn_id, ts, user_id, amount, score, reasons) VALUES (?,?,?,?,?,?)",
                    (rec["txn_id"], rec["ts"], rec["user_id"], rec["amount"], rec["score"], json.dumps(reasons or [])),
                )
            self._pending += 1
            if self._pending >= 500:
                self.conn.commit()
                self._pending = 0

    def flush(self) -> None:
        with self.lock:
            self.conn.commit()
            self._pending = 0

    def stats(self) -> dict:
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(is_alert),0) alerts, COALESCE(SUM(is_fraud),0) frauds,"
                " COALESCE(SUM(is_alert*is_fraud),0) caught, COALESCE(SUM(amount*is_fraud),0) fraud_amt,"
                " COALESCE(SUM(amount*is_fraud*is_alert),0) caught_amt FROM scored"
            ).fetchone()
            lat = [r[0] for r in self.conn.execute("SELECT latency_ms FROM scored ORDER BY latency_ms")]
            by_cat = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT category, COUNT(*) n, SUM(is_alert) alerts FROM scored GROUP BY category ORDER BY alerts DESC"
                )
            ]
            hist = [r[0] for r in self.conn.execute("SELECT score FROM scored ORDER BY ts DESC LIMIT 5000")]
            timeline = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT CAST(ts/3600 AS INTEGER)*3600 AS hour, COUNT(*) n, SUM(is_alert) alerts, SUM(is_fraud) frauds"
                    " FROM scored GROUP BY hour ORDER BY hour DESC LIMIT 48"
                )
            ][::-1]
        d = dict(row)
        n, alerts, frauds = d["n"], d["alerts"], d["frauds"]
        pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 3) if lat else None  # noqa: E731
        return {
            "transactions": n,
            "alerts": alerts,
            "frauds": frauds,
            "caught": d["caught"],
            "precision": round(d["caught"] / alerts, 3) if alerts else None,
            "recall": round(d["caught"] / frauds, 3) if frauds else None,
            "fraud_amount": round(d["fraud_amt"], 2),
            "fraud_amount_caught": round(d["caught_amt"], 2),
            "latency_ms_p50": pct(0.5),
            "latency_ms_p95": pct(0.95),
            "latency_ms_p99": pct(0.99),
            "by_category": by_cat,
            "score_histogram": list(map(int, _hist(hist))),
            "timeline": timeline,
        }

    def alerts(self, limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT a.*, s.is_fraud, s.scenario, s.category, s.city FROM alerts a JOIN scored s USING (txn_id)"
                " ORDER BY a.ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(r), "reasons": json.loads(r["reasons"])} for r in rows]


def _hist(scores: list[float], bins: int = 20) -> list[int]:
    counts = [0] * bins
    for s in scores:
        counts[min(bins - 1, int(s * bins))] += 1
    return counts
