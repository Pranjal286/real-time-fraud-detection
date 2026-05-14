"""End-to-end API tests. Trains a small model on first run."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session", autouse=True)
def _ensure_model() -> None:
    if not Path("models/xgb.pkl").exists():
        subprocess.run(
            [sys.executable, "-m", "src.train", "--rows", "3000", "--epochs", "2"],
            check=True,
        )


@pytest.fixture(scope="session")
def client() -> TestClient:
    from src.api import app
    with TestClient(app) as c:
        yield c


SAFE_TX = {
    "transaction_id": "tx_safe_001",
    "amount": 22.50,
    "merchant_category": "grocery",
    "hour_of_day": 12,
    "device_age_days": 400,
    "country_mismatch": False,
    "card_present": True,
    "tx_count_24h": 2,
    "avg_amount_30d": 60.0,
    "distance_from_home_km": 3.2,
}

RISKY_TX = {
    "transaction_id": "tx_risky_001",
    "amount": 2750.00,
    "merchant_category": "online_retail",
    "hour_of_day": 3,
    "device_age_days": 1,
    "country_mismatch": True,
    "card_present": False,
    "tx_count_24h": 12,
    "avg_amount_30d": 40.0,
    "distance_from_home_km": 8200.0,
}


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client: TestClient) -> None:
    j = client.get("/model/info").json()
    assert "feature_names" in j and len(j["feature_names"]) >= 8
    assert 0.5 < j["auc"] <= 1.0


def test_score_safe(client: TestClient) -> None:
    j = client.post("/score", json=SAFE_TX).json()
    assert j["decision"] in ("ALLOW", "REVIEW")
    assert 0.0 <= j["fraud_probability"] <= 1.0
    assert len(j["top_factors"]) == 3


def test_score_ordering(client: TestClient) -> None:
    p_safe = client.post("/score", json=SAFE_TX).json()["fraud_probability"]
    p_risky = client.post("/score", json=RISKY_TX).json()["fraud_probability"]
    assert p_safe < p_risky, f"safe={p_safe} risky={p_risky}"


def test_validation(client: TestClient) -> None:
    bad = {**SAFE_TX, "hour_of_day": 99}  # out of range
    assert client.post("/score", json=bad).status_code == 422


def test_metrics(client: TestClient) -> None:
    # Hit the API a few times then read metrics
    client.post("/score", json=SAFE_TX)
    client.post("/score", json=RISKY_TX)
    m = client.get("/metrics").json()
    assert m["requests_total"] >= 2
