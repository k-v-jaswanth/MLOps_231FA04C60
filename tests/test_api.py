from fastapi.testclient import TestClient
from pathlib import Path

import src.api as api


class FakeModel:
    def predict(self, frame):
        return [int(frame.iloc[0]["pending_samples"] > 100)]


def setup_function():
    api._model_cache = FakeModel()
    api._model_cache_path = str(api.DEFAULT_MODEL_PATH.resolve())


def test_health_ready():
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["model_ready"] is True


def test_valid_prediction_response_shape():
    sample = {
        "pending_samples": 22,
        "test_complexity": 3,
        "analyzer_availability": 94,
        "staff_on_duty": 10,
        "reagent_stock": 90,
        "promised_turnaround": 180,
        "recent_downtime": 2,
        "urgent_batch": 0,
    }
    response = TestClient(api.app).post("/predict", json=sample)
    assert response.status_code == 200
    assert response.json() == {"prediction": 0, "result": "On Schedule"}


def test_negative_pending_samples_rejected():
    sample = {
        "pending_samples": -1,
        "test_complexity": 3,
        "analyzer_availability": 94,
        "staff_on_duty": 10,
        "reagent_stock": 90,
        "promised_turnaround": 180,
        "recent_downtime": 2,
        "urgent_batch": 0,
    }
    assert TestClient(api.app).post("/predict", json=sample).status_code == 422


def test_analyzer_availability_above_100_rejected():
    sample = {
        "pending_samples": 22,
        "test_complexity": 3,
        "analyzer_availability": 101,
        "staff_on_duty": 10,
        "reagent_stock": 90,
        "promised_turnaround": 180,
        "recent_downtime": 2,
        "urgent_batch": 0,
    }
    assert TestClient(api.app).post("/predict", json=sample).status_code == 422
