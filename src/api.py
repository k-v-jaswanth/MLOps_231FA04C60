"""FastAPI serving application for the frozen trained pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.schema import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "artifacts" / "final_pipeline.joblib"
_model_cache: Any = None
_model_cache_path: str | None = None

app = FastAPI(title="Diagnostic Laboratory Turnaround API", version="1.0.0")


class SampleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pending_samples: int = Field(ge=0, le=180)
    test_complexity: int = Field(ge=1, le=10)
    analyzer_availability: float = Field(ge=40, le=100)
    staff_on_duty: int = Field(ge=2, le=12)
    reagent_stock: float = Field(ge=10, le=100)
    promised_turnaround: int = Field(ge=30, le=240)
    recent_downtime: float = Field(ge=0, le=90)
    urgent_batch: int = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    prediction: int
    result: str


def _load_model() -> Any:
    global _model_cache, _model_cache_path
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))).resolve()
    if _model_cache is None or _model_cache_path != str(model_path):
        if not model_path.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at {model_path}; train the model first.",
            )
        _model_cache = joblib.load(model_path)
        _model_cache_path = str(model_path)
    return _model_cache


@app.get("/health")
def health() -> dict[str, str | bool]:
    path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    return {"status": "ok", "model_ready": _model_cache is not None or path.is_file()}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: SampleRequest) -> PredictionResponse:
    model = _load_model()
    row = pd.DataFrame([request.model_dump()], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(row)[0])
    return PredictionResponse(
        prediction=prediction,
        result="Deadline at Risk" if prediction == 1 else "On Schedule",
    )
