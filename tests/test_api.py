"""Unit tests for FastAPI prediction service (MP213).

Uses FastAPI TestClient to test /health, valid /predict, and validation rules:
- shelf_hours > 25 rejected with HTTP 422
- temp_c < 2.5 rejected with HTTP 422
All tests are self-contained and require no raw or processed CSV files.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest
from fastapi.testclient import TestClient

from app.main import app, load_model


@pytest.fixture(scope="module")
def client():
    """Create a test client fixture for the FastAPI app."""
    # Ensure model is initialized
    load_model()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """Valid sample request containing all 8 required fields."""
    return {
        "price_rs": 45.0,
        "temp_c": 28.5,
        "footfall_index": 72.0,
        "competitor_shops": 3,
        "shelf_hours": 12.0,
        "orders_previous_day": 310.0,
        "day_type": "weekday",
        "outlet": "Mall Road",
    }


def test_health_endpoint(client: TestClient):
    """GET /health must return HTTP 200 and {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"
    assert "model_loaded" in data


def test_predict_valid_payload(client: TestClient, valid_payload: dict):
    """POST /predict with valid payload must return HTTP 200 and a numeric prediction."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data.get("status") == "ok"


def test_predict_rejects_shelf_hours_above_25(client: TestClient, valid_payload: dict):
    """Client rule 1: shelf_hours > 25 must be rejected with HTTP 422."""
    bad_payload = dict(valid_payload, shelf_hours=25.5)
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_accepts_shelf_hours_boundary(client: TestClient, valid_payload: dict):
    """shelf_hours == 25.0 is the upper limit and should be accepted."""
    boundary_payload = dict(valid_payload, shelf_hours=25.0)
    response = client.post("/predict", json=boundary_payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_rejects_temp_c_below_2_5(client: TestClient, valid_payload: dict):
    """Client rule 2: temp_c < 2.5 is always a typing mistake and must be rejected with HTTP 422."""
    bad_payload = dict(valid_payload, temp_c=2.4)
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_accepts_temp_c_boundary(client: TestClient, valid_payload: dict):
    """temp_c == 2.5 is the minimum allowed temperature and should be accepted."""
    boundary_payload = dict(valid_payload, temp_c=2.5)
    response = client.post("/predict", json=boundary_payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_missing_required_fields(client: TestClient, valid_payload: dict):
    """Omitting any of the 8 required fields must return HTTP 422."""
    incomplete_payload = dict(valid_payload)
    del incomplete_payload["outlet"]
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422


def test_predict_forbid_extra_leaking_fields(client: TestClient, valid_payload: dict):
    """Extra fields (such as leaking column loaves_in_closing_register) must be rejected with 422."""
    extra_payload = dict(valid_payload, loaves_in_closing_register=400)
    response = client.post("/predict", json=extra_payload)
    assert response.status_code == 422
