import numpy as np
import pytest

from src.model import ThresholdedClassifier


class ProbabilityEstimator:
    def predict_proba(self, frame):
        return np.asarray([[0.7, 0.3], [0.4, 0.6]])


def test_thresholded_classifier_applies_selected_boundary():
    model = ThresholdedClassifier(ProbabilityEstimator(), threshold=0.55)
    assert model.predict(None).tolist() == [0, 1]


def test_thresholded_classifier_rejects_out_of_range_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        ThresholdedClassifier(ProbabilityEstimator(), threshold=1.1)
