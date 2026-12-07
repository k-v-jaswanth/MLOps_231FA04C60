"""Create deterministic normal-operation and changed-condition raw datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import DATA_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def _rounded_map(draws: np.ndarray, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    physical = np.rint(low + draws * (high - low)).astype(int)
    normalized = (physical - low) / (high - low)
    return physical, normalized


def generate_dataset(version: str, n_records: int, seed: int) -> pd.DataFrame:
    """Generate one dataset according to the requested version distributions."""
    if version not in {"V1", "V2"}:
        raise ValueError("version must be V1 or V2")
    if n_records <= 0:
        raise ValueError("n_records must be positive")

    rng = np.random.default_rng(seed)
    draws = {name: rng.uniform(0.0, 1.0, n_records) for name in "abcdefgh"}
    if version == "V2":
        draws["a"] = rng.uniform(0.25, 1.0, n_records)
        draws["c"] = rng.uniform(0.0, 0.75, n_records)
        draws["g"] = rng.uniform(0.25, 1.0, n_records)
        draws["d"] = rng.uniform(0.0, 0.75, n_records)

    pending, a = _rounded_map(draws["a"], 0, 180)
    complexity, b = _rounded_map(draws["b"], 1, 10)
    availability = 40 + draws["c"] * 60
    c = (availability - 40) / 60
    staff, d = _rounded_map(draws["d"], 2, 12)
    reagent = 10 + draws["e"] * 90
    e = (reagent - 10) / 90
    promised, f = _rounded_map(draws["f"], 30, 240)
    downtime = draws["g"] * 90
    g = downtime / 90
    urgent = rng.binomial(1, 0.5, n_records)
    h = urgent.astype(float)

    risk = (
        0.18 * a
        + 0.14 * b
        + 0.13 * (1 - c)
        + 0.10 * (1 - d)
        + 0.07 * (1 - e)
        + 0.15 * (1 - f)
        + 0.09 * g
        + 0.05 * h
        + 0.15 * a * (1 - c)
    )
    labels = ((risk + rng.normal(0.0, 0.09, n_records)) >= 0.53).astype(int)

    frame = pd.DataFrame(
        {
            "record_id": [f"{version}-{index + 1:04d}" for index in range(n_records)],
            "pending_samples": pending,
            "test_complexity": complexity,
            "analyzer_availability": availability,
            "staff_on_duty": staff,
            "reagent_stock": reagent,
            "promised_turnaround": promised,
            "recent_downtime": downtime,
            "urgent_batch": urgent,
            TARGET_COLUMN: labels,
        },
        columns=DATA_COLUMNS,
    )
    assert frame["record_id"].is_unique
    assert list(frame.columns) == DATA_COLUMNS
    return frame


def write_datasets(output_dir: Path = RAW_DIR) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    for version, count, seed in (("V1", 800, 42), ("V2", 400, 43)):
        path = output_dir / f"{version.lower()}.csv"
        generate_dataset(version, count, seed).to_csv(path, index=False)
        generated[version] = path
    return generated


if __name__ == "__main__":
    for name, path in write_datasets().items():
        print(f"{name}: {path}")
