"""Batch prediction CLI: python predict.py --input file.csv --output predictions.csv."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd

from src.schema import FEATURE_COLUMNS, IDENTIFIER_COLUMN, validate_feature_frame

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict laboratory deadline misses from CSV.")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    frame = pd.read_csv(input_path)
    features = validate_feature_frame(frame)
    model_path = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "final_pipeline.joblib"))
    if not model_path.is_file():
        parser.error(f"Model artifact not found: {model_path}; run the training pipeline first.")
    model = joblib.load(model_path)
    ids = (
        frame[IDENTIFIER_COLUMN].astype(str)
        if IDENTIFIER_COLUMN in frame.columns
        else pd.Series([f"inference-{index + 1}" for index in range(len(frame))])
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            IDENTIFIER_COLUMN: ids,
            "prediction": model.predict(features).astype(int),
        }
    ).to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
