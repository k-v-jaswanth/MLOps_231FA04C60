"""Exercise API requests without Swagger UI and save the outputs for the report."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app

ROOT = Path(__file__).resolve().parents[1]

valid_samples = [
    {
        "pending_samples": 22,
        "test_complexity": 3,
        "analyzer_availability": 94,
        "staff_on_duty": 10,
        "reagent_stock": 90,
        "promised_turnaround": 180,
        "recent_downtime": 2,
        "urgent_batch": 0,
    },
    {
        "pending_samples": 160,
        "test_complexity": 9,
        "analyzer_availability": 48,
        "staff_on_duty": 3,
        "reagent_stock": 25,
        "promised_turnaround": 45,
        "recent_downtime": 75,
        "urgent_batch": 1,
    },
]


def run_demo() -> str:
    client = TestClient(app)
    outputs = []
    for sample in valid_samples:
        response = client.post("/predict", json=sample)
        response.raise_for_status()
        outputs.append({"status_code": response.status_code, "response": response.json()})
    invalid_sample = {**valid_samples[0], "pending_samples": -1}
    invalid_response = client.post("/predict", json=invalid_sample)
    outputs.append(
        {
            "status_code": invalid_response.status_code,
            "response": invalid_response.json(),
        }
    )
    if invalid_response.status_code != 422:
        raise RuntimeError(f"Expected invalid request status 422, got {invalid_response.status_code}")
    output_path = ROOT / "artifacts" / "api_demo_outputs.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(json.dumps(outputs, indent=2))
    return str(output_path)


def main() -> None:
    run_demo()


if __name__ == "__main__":
    main()
