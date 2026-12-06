import json
import threading
import urllib.request

import numpy as np
import pytest

from fraudlens.cli import main, split_at
from fraudlens.drift import drift_report, psi
from fraudlens.features import FEATURES, FeatureStore, build_matrix
from fraudlens.model import evaluate_scores, rules_baseline, threshold_for_precision, time_split, train
from fraudlens.registry import ModelRegistry
from fraudlens.server import make_server
from fraudlens.simulate import CITIES, Transaction, haversine_km, simulate
from fraudlens.store import Store
from fraudlens.stream import InMemoryBroker, ScoringService, replay, replay_evaluate, warm_up

SMALL = {"n_users": 400, "days": 24, "fraud_users": 0.15, "seed": 3}


@pytest.fixture(scope="module")
def world():
    return simulate(**SMALL)


@pytest.fixture(scope="module")
def trained(world):
    hist, _ = split_at(world, 18)
    return train(hist)


def txn(**kw) -> Transaction:
    base = dict(
        txn_id="x",
        ts=1_767_225_600.0,
        user_id="u1",
        amount=100.0,
        merchant_id="m1",
        category="grocery",
        city="Mumbai",
        lat=19.08,
        lon=72.88,
        device_id="d1",
        card_present=True,
    )
    return Transaction(**{**base, **kw})


# ----------------------------------------------------------------------------- data & features


def test_simulation_is_deterministic_sorted_and_labelled(world):
    again = simulate(**SMALL)
    assert [t.txn_id for t in world[:50]] == [t.txn_id for t in again[:50]]
    assert all(a.ts <= b.ts for a, b in zip(world, world[1:]))
    scenarios = {t.scenario for t in world if t.is_fraud}
    assert {"card_testing", "account_takeover", "stolen_card"} <= scenarios
    assert 0.001 < np.mean([t.is_fraud for t in world]) < 0.05


def test_drift_scenario_only_after_drift_day():
    txns = simulate(n_users=300, days=20, fraud_users=0.3, seed=1, drift_after_day=10)
    day0 = txns[0].ts - txns[0].ts % 86_400
    gift = [t for t in txns if t.scenario == "gift_card_cashout"]
    assert gift and all(t.ts >= day0 + 10 * 86_400 for t in gift)


def test_haversine():
    assert haversine_km(*CITIES["Mumbai"], *CITIES["Delhi"]) == pytest.approx(1150, rel=0.03)


def test_features_are_point_in_time_and_pure():
    fs = FeatureStore()
    t1, t2 = txn(), txn(txn_id="y", ts=1_767_225_660.0, amount=5000.0, device_id="d9", lat=28.61, lon=77.21)
    f1 = fs.process(t1)
    assert f1["user_txn_count"] == 0 and f1["txn_count_1h"] == 0 and f1["is_new_device"] == 0
    before = fs.features(t2)
    assert fs.features(t2) == before  # features() does not mutate state
    assert before["user_txn_count"] == 1 and before["txn_count_10m"] == 1
    assert before["is_new_device"] == 1 and before["amount_to_user_mean"] > 40
    assert before["speed_kmh"] > 10_000  # Mumbai → Delhi in one minute: impossible travel


def test_training_serving_parity(world):
    """The offline matrix and the online scorer must compute identical features."""
    sample = world[:3000]
    X, _ = build_matrix(sample, use_labels=False)
    fs = FeatureStore()
    online = []
    for t in sample:
        f = fs.process(t)
        online.append([f[k] for k in FEATURES])
    np.testing.assert_allclose(X, online)


# ----------------------------------------------------------------------------- modelling


def test_time_split_is_chronological(world):
    tr, va, te = time_split(world)
    assert world[tr.stop - 1].ts <= world[va.start].ts <= world[va.stop - 1].ts <= world[te.start].ts


def test_threshold_hits_target_precision():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    s = np.clip(y * 0.6 + rng.random(5000) * 0.5, 0, 1)
    t = threshold_for_precision(y, s, 0.9)
    m = evaluate_scores(y, s, t, np.ones(5000))
    assert m["precision"] >= 0.9 and m["recall"] > 0.3


def test_model_beats_baselines(trained):
    m = trained.metrics
    assert m["pr_auc"] > trained.baselines["logistic_regression"]["pr_auc"] > trained.baselines["rules"]["pr_auc"]
    assert m["pr_auc"] > 0.6 and m["recall"] > 0.5
    assert trained.data["train"] > trained.data["test"] > 0


def test_rules_baseline_shape(trained):
    assert rules_baseline(trained.X_test).shape == trained.y_test.shape


# ----------------------------------------------------------------------------- MLOps


def test_registry_champion_challenger(tmp_path, trained):
    reg = ModelRegistry(tmp_path)
    v1 = reg.register(trained.model, {"pr_auc": 0.80, "recall": 0.7, "precision": 0.8}, reference=trained.X_train_sample)
    assert reg.promote_if_better(v1)[0] and reg.production() == v1
    v2 = reg.register(trained.model, {"pr_auc": 0.75, "recall": 0.7, "precision": 0.8})
    promoted, msg = reg.promote_if_better(v2)
    assert not promoted and reg.production() == v1 and "challenger" in msg
    model, meta = reg.load()
    assert meta["version"] == v1 and len(meta["artifact_sha256"]) == 64
    assert reg.reference().shape[1] == len(FEATURES)
    with pytest.raises(ValueError):
        reg.promote("v9999")


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20_000)
    assert psi(a, rng.normal(0, 1, 20_000)) < 0.01
    assert psi(a, rng.normal(1, 1, 20_000)) > 0.25
    assert psi(np.zeros(100), np.zeros(100)) < 1e-6


def test_drift_report_skips_cumulative_features(trained):
    ref = trained.X_train_sample
    rep = drift_report(ref, ref + 0, FEATURES)
    assert "user_txn_count" not in rep["features"] and not rep["retrain_recommended"]
    shifted = ref.copy()
    shifted[:, FEATURES.index("amount")] *= 10
    assert drift_report(ref, shifted, FEATURES)["top_drifted"][0]["feature"] == "amount"


# ----------------------------------------------------------------------------- streaming & serving


def test_stream_pipeline_publishes_alerts(world, trained):
    hist, future = split_at(world, 18)
    fs = FeatureStore()
    warm_up(fs, hist)
    broker = InMemoryBroker()
    svc = ScoringService(trained.model, broker, Store(), "test", fs)
    n = replay(broker, future)
    assert svc.run(max_messages=n) == n
    stats = svc.store.stats()
    assert stats["transactions"] == n and stats["alerts"] > 0 and stats["recall"] > 0.5
    alert = broker.consume("alerts", timeout=0.1)
    assert alert and alert["is_alert"] == 1 and isinstance(alert["reasons"], list)


def test_micro_batch_equals_single_event_scoring(world, trained):
    hist, future = split_at(world, 18)
    a, b = FeatureStore(), FeatureStore()
    warm_up(a, hist)
    warm_up(b, hist)
    s1 = ScoringService(trained.model, InMemoryBroker(), Store(), features=a)
    s2 = ScoringService(trained.model, InMemoryBroker(), Store(), features=b)
    batch = [r["score"] for r in s1.score_batch(future[:300])]
    single = [s2.score(t)["score"] for t in future[:300]]
    np.testing.assert_allclose(batch, single, atol=1e-5)


def test_replay_evaluate_reports_scenarios(world, trained):
    hist, future = split_at(world, 18)
    stats, _ = replay_evaluate(trained.model, hist, future)
    assert stats["recall_by_scenario"] and set(stats["recall_by_scenario"]) <= {
        "card_testing",
        "account_takeover",
        "stolen_card",
        "merchant_scam",
    }


def test_http_api(world, trained):
    hist, future = split_at(world, 18)
    fs = FeatureStore()
    warm_up(fs, hist)
    svc = ScoringService(trained.model, InMemoryBroker(), Store(), "v-test", fs)
    svc.score_batch(future[:1200])
    server = make_server(
        svc, {"version": "v-test", "kind": "hgb", "threshold": 0.5, "metrics": {"pr_auc": 0.9}}, trained.X_train_sample, port=0
    )
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    get = lambda p: json.loads(urllib.request.urlopen(base + p).read())  # noqa: E731
    try:
        assert get("/api/health")["status"] == "ok"
        assert get("/api/stats")["transactions"] == 1200
        assert isinstance(get("/api/alerts?limit=5"), list)
        assert "top_drifted" in get("/api/drift")
        assert b"FraudLens" in urllib.request.urlopen(base + "/").read()
        body = json.dumps({**future[1500].to_dict()}).encode()
        scored = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/score", data=body)).read())
        assert 0 <= scored["score"] <= 1 and scored["model_version"] == "v-test"
        bad = urllib.request.Request(base + "/api/score", data=b'{"amount": 5}')
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(bad)
        assert err.value.code == 400
    finally:
        server.shutdown()


def test_cli_train_monitor_models(tmp_path, capsys):
    reg = str(tmp_path / "models")
    small = ["--users", "400", "--days", "24", "--cutoff-day", "18", "--fraud-users", "0.15", "--seed", "3", "--registry", reg]
    assert main(["train", *small]) == 0
    assert "→ production" in capsys.readouterr().out
    assert main(["train", *small, "--min-gain", "1.0"]) == 0  # identical challenger can't beat champion by 1.0
    assert "stays in production" in capsys.readouterr().out
    assert main(["monitor", *small]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["transactions"] > 0 and "performance_alert" in out
    assert main(["models", "--registry", reg]) == 0
    assert "★ production" in capsys.readouterr().out
