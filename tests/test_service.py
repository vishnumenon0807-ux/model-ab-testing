import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db}"
    os.environ["EXPERIMENTS_FILE"] = str(ROOT / "experiments.yaml")
    from fastapi.testclient import TestClient
    from abtest.service import app
    return TestClient(app)


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and "affinity-v1" in r.json()["models"]


def test_same_user_same_arm(client):
    arms = {client.get("/recommend", params={"user_id": 123}).json()["arm"] for _ in range(5)}
    assert len(arms) == 1


def test_click_flow_and_idempotency(client):
    rec = client.get("/recommend", params={"user_id": 7}).json()
    assert client.post("/events/click", json={"request_id": rec["request_id"]}).status_code == 200
    assert client.post("/events/click", json={"request_id": rec["request_id"]}).status_code == 200
    assert client.post("/events/click", json={"request_id": "nope"}).status_code == 404
    res = client.get("/experiments/featured-item-v1/results").json()
    total_clicks = sum(a["clicks"] for a in res["arms"].values())
    assert total_clicks == 1   # the duplicate click was not counted twice


def test_unknown_experiment(client):
    assert client.get("/recommend", params={"user_id": 1, "experiment_id": "x"}).status_code == 404


def test_dashboard_served(client):
    assert "Model A/B tests" in client.get("/dashboard").text
