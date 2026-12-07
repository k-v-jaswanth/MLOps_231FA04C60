"""Shared data schema and input validation."""

from __future__ import annotations

from typing import Any

import pandas as pd

FEATURE_COLUMNS = [
    "pending_samples",
    "test_complexity",
    "analyzer_availability",
    "staff_on_duty",
    "reagent_stock",
    "promised_turnaround",
    "recent_downtime",
    "urgent_batch",
]
TARGET_COLUMN = "deadline_missed"
IDENTIFIER_COLUMN = "record_id"
DATA_COLUMNS = [IDENTIFIER_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

RANGES = {
    "pending_samples": (0, 180),
    "test_complexity": (1, 10),
    "analyzer_availability": (40, 100),
    "staff_on_duty": (2, 12),
    "reagent_stock": (10, 100),
    "promised_turnaround": (30, 240),
    "recent_downtime": (0, 90),
    "urgent_batch": (0, 1),
}


def validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated frame with exactly the model's raw predictors."""
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {', '.join(missing)}")
    values = frame.loc[:, FEATURE_COLUMNS].copy()
    if values.isna().any().any():
        raise ValueError("Input features must not contain missing values")
    for column, (lower, upper) in RANGES.items():
        if not values[column].between(lower, upper).all():
            raise ValueError(f"{column} must be between {lower} and {upper}")
    return values


def validate_input_record(payload: dict[str, Any]) -> dict[str, float | int]:
    """Validate one API sample and return fields in canonical schema order."""
    missing = [column for column in FEATURE_COLUMNS if column not in payload]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")
    result: dict[str, float | int] = {}
    for column in FEATURE_COLUMNS:
        value = payload[column]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{column} must be numeric")
        lower, upper = RANGES[column]
        if not lower <= value <= upper:
            raise ValueError(f"{column} must be between {lower} and {upper}")
        if column in {"pending_samples", "staff_on_duty", "test_complexity", "promised_turnaround", "recent_downtime", "urgent_batch"} and int(value) != value:
            raise ValueError(f"{column} must be an integer")
        result[column] = value
    return result
