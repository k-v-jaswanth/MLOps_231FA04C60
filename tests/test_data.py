from src.generate_data import generate_dataset
from src.schema import DATA_COLUMNS, FEATURE_COLUMNS
from src.train import split_dataset


def test_generators_are_reproducible_and_respect_schema_and_ranges():
    v1 = generate_dataset("V1", 800, 42)
    assert v1.equals(generate_dataset("V1", 800, 42))
    assert list(v1.columns) == DATA_COLUMNS
    assert len(v1) == 800
    assert v1["record_id"].is_unique
    assert v1["pending_samples"].between(0, 180).all()
    assert v1["analyzer_availability"].between(40, 100).all()
    assert v1["deadline_missed"].isin([0, 1]).all()


def test_changed_condition_ranges_shift_expected_fields():
    v2 = generate_dataset("V2", 400, 43)
    assert len(v2) == 400
    assert v2["pending_samples"].mean() > 80
    assert v2["analyzer_availability"].mean() < 70
    assert v2["recent_downtime"].mean() > 45
    assert set(FEATURE_COLUMNS).issubset(v2.columns)


def test_splits_are_disjoint_and_exact_size():
    frame = generate_dataset("V1", 800, 42)
    splits = split_dataset(frame, "V1")
    assert {name: len(part) for name, part in splits.items()} == {
        "train": 480,
        "validation": 160,
        "test": 160,
    }
    ids = [set(part["record_id"]) for part in splits.values()]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
