"""HTTP API + live dashboard (standard library server).

GET  /                 dashboard
GET  /api/health
GET  /api/stats        KPIs, latency percentiles, hourly timeline, score histogram
GET  /api/alerts       latest alerts with reasons and (simulated) ground truth
GET  /api/model        production model metadata
GET  /api/drift        PSI of live features vs. the training reference
POST /api/score        score one transaction (JSON body with Transaction fields)
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .drift import drift_report
from .features import FEATURES
from .simulate import Transaction
from .stream import ScoringService

DASHBOARD = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
REQUIRED = {"txn_id", "ts", "user_id", "amount", "merchant_id", "category", "city", "lat", "lon", "device_id", "card_present"}


def make_server(service: ScoringService, metadata: dict, reference: np.ndarray | None, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body, ctype="application/json") -> None:
            data = body.encode() if isinstance(body, str) else json.dumps(body, default=float).encode()
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(data)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, DASHBOARD, "text/html; charset=utf-8")
            if url.path == "/api/health":
                return self._send(200, {"status": "ok", "processed": service.processed})
            if url.path == "/api/stats":
                return self._send(200, service.store.stats())
            if url.path == "/api/alerts":
                limit = int(parse_qs(url.query).get("limit", ["50"])[0])
                return self._send(200, service.store.alerts(min(limit, 500)))
            if url.path == "/api/model":
                return self._send(200, metadata)
            if url.path == "/api/drift":
                live = np.array(service.recent_features[-5000:])
                if reference is None or len(live) < 500:
                    return self._send(200, {"message": f"collecting live data ({len(live)}/500)"})
                rep = drift_report(reference, live, FEATURES, service.model.score(reference[:3000]), service.model.score(live))
                rep["n_live"] = len(live)
                return self._send(200, rep)
            return self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if urlparse(self.path).path != "/api/score":
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                missing = REQUIRED - body.keys()
                if missing:
                    return self._send(400, {"error": f"missing fields: {', '.join(sorted(missing))}"})
                txn = Transaction(
                    **{k: body[k] for k in REQUIRED}, is_fraud=int(body.get("is_fraud", 0)), scenario=body.get("scenario", "unknown")
                )
                return self._send(200, service.score(txn))
            except (ValueError, TypeError) as exc:
                return self._send(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)
