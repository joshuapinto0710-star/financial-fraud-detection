"""FastAPI endpoint tests using synthetic transaction values."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from src.predict import predict_transaction


@pytest.fixture
def client() -> TestClient:
    """Create an in-process API client; no server is exposed."""
    with TestClient(api_main.app) as test_client:
        yield test_client


@pytest.fixture
def synthetic_transaction() -> dict[str, float]:
    """Return one synthetic transaction with all 30 API inputs."""
    return {"Time": 3600.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 12.5}


def test_get_root_returns_api_metadata(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["api_name"] == api_main.app.title
    assert response.json()["version"] == api_main.app.version
    assert "Welcome" in response.json()["message"]


def test_get_health_reports_saved_artifact(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_available": True}


def test_get_health_returns_503_when_artifact_is_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_artifact = Mock()
    missing_artifact.is_file.return_value = False
    monkeypatch.setattr(api_main, "MODEL_PATH", missing_artifact)

    response = client.get("/health")

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_post_predict_matches_shared_prediction_module(
    client: TestClient, synthetic_transaction: dict[str, float]
) -> None:
    response = client.post("/predict", json=synthetic_transaction)

    assert response.status_code == 200
    assert response.json() == predict_transaction(synthetic_transaction)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.pop("V1"),
        lambda payload: payload.update(Unexpected=1.0),
        lambda payload: payload.update(V1="not numeric"),
        lambda payload: payload.update(V1=True),
    ],
    ids=["missing-feature", "unexpected-feature", "nonnumeric", "boolean"],
)
def test_post_predict_rejects_invalid_payloads(
    client: TestClient,
    synthetic_transaction: dict[str, float],
    mutate,
) -> None:
    payload = synthetic_transaction.copy()
    mutate(payload)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_post_predict_rejects_nonfinite_json_values(
    client: TestClient,
    synthetic_transaction: dict[str, float],
    token: str,
) -> None:
    payload = synthetic_transaction.copy()
    raw_json = json.dumps(payload).replace('"V1": 0.0', f'"V1": {token}')

    response = client.post(
        "/predict", content=raw_json, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422
