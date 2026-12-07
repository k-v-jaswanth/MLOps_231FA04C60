"""Inference wrapper for a validation-calibrated probability threshold."""

from __future__ import annotations

import numpy as np


class ThresholdedClassifier:
    def __init__(self, estimator: object, threshold: float):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.estimator = estimator
        self.threshold = threshold

    def predict_proba(self, X: object) -> np.ndarray:
        return self.estimator.predict_proba(X)

    def predict(self, X: object) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
