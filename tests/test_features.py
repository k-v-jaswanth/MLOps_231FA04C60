from pandas.testing import assert_frame_equal

from src.features import LaboratoryFeatureEngineer, build_feature_store
from src.generate_data import generate_dataset
from src.schema import FEATURE_COLUMNS


def test_feature_store_and_training_inference_transform_are_identical(tmp_path):
    source = tmp_path / "v1.csv"
    output = tmp_path / "feature_store.csv"
    frame = generate_dataset("V1", 40, 42)
    frame.to_csv(source, index=False)
    stored = build_feature_store({"V1": source}, output)

    training = frame.iloc[:30][FEATURE_COLUMNS]
    inference = frame.iloc[30:][FEATURE_COLUMNS]
    transformer = LaboratoryFeatureEngineer().fit(training)
    training_features = transformer.transform(training)
    inference_features = transformer.transform(inference)

    assert_frame_equal(
        stored.iloc[:30][training_features.columns].reset_index(drop=True),
        training_features.reset_index(drop=True),
        check_dtype=False,
    )
    assert_frame_equal(
        transformer.transform(inference),
        LaboratoryFeatureEngineer().fit(training).transform(inference),
    )
    assert set(["workload_per_staff", "queue_availability_pressure"]).issubset(
        stored.columns
    )
    assert "deadline_missed" not in inference_features.columns
    assert "record_id" not in inference_features.columns
