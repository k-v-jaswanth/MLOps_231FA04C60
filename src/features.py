"""Shared, leakage-safe feature engineering for training and inference."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.schema import FEATURE_COLUMNS

BASE_FEATURES = FEATURE_COLUMNS
ENGINEERED_FEATURES = ["workload_per_staff", "queue_availability_pressure"]
FEATURE_SETS = {
    "raw": BASE_FEATURES,
    "engineered": [*BASE_FEATURES, *ENGINEERED_FEATURES],
}


class LaboratoryFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add operational features; same transform is used in serving."""

    def __init__(self, feature_set: str = "engineered"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: object = None) -> "LaboratoryFeatureEngineer":
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        missing = [column for column in BASE_FEATURES if column not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {', '.join(missing)}")
        self.feature_names_in_ = list(BASE_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        missing = [column for column in BASE_FEATURES if column not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {', '.join(missing)}")
        output = X.loc[:, BASE_FEATURES].copy()
        if self.feature_set == "engineered":
            output["workload_per_staff"] = output["pending_samples"] / output["staff_on_duty"]
            output["queue_availability_pressure"] = (
                output["pending_samples"] / 180
            ) * (1 - (output["analyzer_availability"] - 40) / 60)
        elif self.feature_set != "raw":
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        return output

    def get_feature_names_out(self, input_features: object = None) -> list[str]:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        return list(FEATURE_SETS[self.feature_set])


def build_feature_store(raw_paths: dict[str, object], output_path: object) -> pd.DataFrame:
    """Persist raw records plus derived features for reuse and inspection."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for version, source in raw_paths.items():
        frame = pd.read_csv(source)
        engineer = LaboratoryFeatureEngineer().fit(frame[BASE_FEATURES])
        derived = engineer.transform(frame[BASE_FEATURES])[ENGINEERED_FEATURES]
        stored = pd.concat([frame, derived], axis=1)
        stored.insert(0, "data_version", version)
        frames.append(stored)
    feature_store = pd.concat(frames, ignore_index=True)
    feature_store.to_csv(output_path, index=False)
    return feature_store
