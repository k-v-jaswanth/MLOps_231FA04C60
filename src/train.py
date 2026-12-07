"""Training, validation-only model selection, MLflow tracking, and test evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import LaboratoryFeatureEngineer
from src.model import ThresholdedClassifier
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN

ROOT = Path(__file__).resolve().parents[1]
RAW_FILES = {"V1": ROOT / "data" / "raw" / "v1.csv", "V2": ROOT / "data" / "raw" / "v2.csv"}
SPLIT_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_NAME = "LabTurnaroundDelayClassifier"
METRIC_NAMES = ("macro_f1", "precision", "recall", "accuracy")


def split_dataset(frame: pd.DataFrame, version: str) -> dict[str, pd.DataFrame]:
    """Make deterministic stratified 60/20/20 partitions for one version."""
    train, remaining = train_test_split(
        frame,
        test_size=0.4,
        random_state=21,
        stratify=frame[TARGET_COLUMN],
    )
    validation, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=21,
        stratify=remaining[TARGET_COLUMN],
    )
    return {
        "train": train.assign(data_version=version, partition="train"),
        "validation": validation.assign(data_version=version, partition="validation"),
        "test": test.assign(data_version=version, partition="test"),
    }


def make_splits(raw_files: dict[str, Path] = RAW_FILES) -> dict[str, pd.DataFrame]:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    partitions: dict[str, list[pd.DataFrame]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for version, path in raw_files.items():
        version_splits = split_dataset(pd.read_csv(path), version)
        for partition, frame in version_splits.items():
            partitions[partition].append(frame)
            frame.to_csv(SPLIT_DIR / f"{version.lower()}_{partition}.csv", index=False)
    combined = {
        partition: pd.concat(frames, ignore_index=True)
        for partition, frames in partitions.items()
    }
    manifest = pd.concat(combined.values(), ignore_index=True)[
        ["record_id", "data_version", "partition"]
    ]
    manifest.to_csv(SPLIT_DIR / "split_manifest.csv", index=False)
    return combined


def make_pipeline(feature_set: str, classifier: Any) -> Pipeline:
    return Pipeline(
        [
            ("features", LaboratoryFeatureEngineer(feature_set=feature_set)),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def select_decision_threshold(
    estimator: Pipeline, X_validation: pd.DataFrame, y_validation: pd.Series
) -> float:
    """Choose a binary decision threshold using validation macro F1 only."""
    probabilities = estimator.predict_proba(X_validation)[:, 1]
    best_threshold = 0.5
    best_key = (-1.0, -1.0, -1.0)
    for threshold in np.linspace(0.25, 0.75, 101):
        predictions = (probabilities >= threshold).astype(int)
        metrics = calculate_metrics(y_validation, predictions)
        key = (
            metrics["macro_f1"],
            metrics["accuracy"],
            -abs(float(threshold) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def _candidate_estimators(seed: int) -> list[tuple[str, str, Any, dict[str, Any]]]:
    return [
        (
            "logistic_regression",
            "raw",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
            {},
        ),
        (
            "random_forest",
            "raw",
            RandomForestClassifier(
                n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            {"classifier__max_depth": [None, 8], "classifier__min_samples_leaf": [1, 3]},
        ),
        (
            "gradient_boosting",
            "engineered",
            GradientBoostingClassifier(random_state=seed),
            {},
        ),
        (
            "logistic_regression",
            "engineered",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
            {},
        ),
        (
            "random_forest",
            "engineered",
            RandomForestClassifier(
                n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            {"classifier__max_depth": [None, 8], "classifier__min_samples_leaf": [1, 3]},
        ),
        (
            "gradient_boosting",
            "raw",
            GradientBoostingClassifier(random_state=seed),
            {},
        ),
    ]


def _setup_mlflow() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = ROOT / "mlruns" / "mlflow.db"
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    mlflow.set_experiment("diagnostic-lab-turnaround")


def train_evaluate(seed: int = 21) -> dict[str, Any]:
    """Select using validation, then evaluate selected and baseline on locked tests."""
    splits = make_splits()
    train_frame = splits["train"]
    validation_frame = splits["validation"]
    X_train = train_frame[FEATURE_COLUMNS]
    y_train = train_frame[TARGET_COLUMN]
    X_validation = validation_frame[FEATURE_COLUMNS]
    y_validation = validation_frame[TARGET_COLUMN]
    data_versions = sorted(train_frame["data_version"].unique().tolist())

    _setup_mlflow()
    candidate_results: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    for model_name, feature_set, classifier, grid in _candidate_estimators(seed):
        pipeline = make_pipeline(feature_set, classifier)
        if grid:
            search = GridSearchCV(
                pipeline,
                grid,
                cv=3,
                scoring="f1_macro",
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            params = search.best_params_
            cv_macro_f1 = float(search.best_score_)
        else:
            pipeline.fit(X_train, y_train)
            params = classifier.get_params(deep=False)
            cv_macro_f1 = None

        decision_threshold = select_decision_threshold(
            pipeline, X_validation, y_validation
        )
        validation_metrics = calculate_metrics(
            y_validation,
            ThresholdedClassifier(pipeline, decision_threshold).predict(X_validation),
        )
        key = f"{model_name}__{feature_set}"
        fitted[key] = pipeline
        candidate = {
            "candidate": key,
            "model": model_name,
            "feature_set": feature_set,
            "parameters": params,
            "decision_threshold": decision_threshold,
            "cv_macro_f1": cv_macro_f1,
            "validation": validation_metrics,
        }
        candidate_results.append(candidate)

        with mlflow.start_run(run_name=key) as candidate_run:
            mlflow.set_tags(
                {
                    "data_versions": ",".join(data_versions),
                    "feature_set": feature_set,
                    "model_type": model_name,
                    "selection_split": "validation",
                }
            )
            mlflow.log_param("random_seed", seed)
            mlflow.log_param("dataset_versions", ",".join(data_versions))
            mlflow.log_param("feature_set", feature_set)
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("decision_threshold", decision_threshold)
            for param_name, param_value in params.items():
                mlflow.log_param(param_name, str(param_value))
            for metric_name in METRIC_NAMES:
                mlflow.log_metric(f"validation_{metric_name}", validation_metrics[metric_name])
            if cv_macro_f1 is not None:
                mlflow.log_metric("training_cv_macro_f1", cv_macro_f1)
            candidate["mlflow_run_id"] = candidate_run.info.run_id

    # Sorting by macro F1, then accuracy, is deterministic; test data is not consulted.
    selected = max(
        candidate_results,
        key=lambda item: (
            item["validation"]["macro_f1"],
            item["validation"]["accuracy"],
            item["candidate"],
        ),
    )
    best_model = ThresholdedClassifier(
        fitted[selected["candidate"]], selected["decision_threshold"]
    )
    logistic_candidates = [
        item for item in candidate_results if item["model"] == "logistic_regression"
    ]
    baseline_result = max(
        logistic_candidates,
        key=lambda item: (
            item["validation"]["macro_f1"],
            item["validation"]["accuracy"],
            item["candidate"],
        ),
    )
    baseline_model = ThresholdedClassifier(
        fitted[baseline_result["candidate"]],
        baseline_result["decision_threshold"],
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "final_pipeline.joblib"
    import joblib

    joblib.dump(best_model, model_path)
    test_frame = splits["test"]
    test_results: dict[str, Any] = {}
    for version in ("V1", "V2", "pooled"):
        if version == "pooled":
            evaluation = test_frame
        else:
            evaluation = test_frame[test_frame["data_version"] == version]
        X_test = evaluation[FEATURE_COLUMNS]
        y_test = evaluation[TARGET_COLUMN]
        test_results[version] = {
            "selected": calculate_metrics(y_test, best_model.predict(X_test)),
            "logistic_regression_baseline": calculate_metrics(
                y_test, baseline_model.predict(X_test)
            ),
            "records": int(len(evaluation)),
        }

    results = {
        "selected_candidate": selected["candidate"],
        "selected_model": selected["model"],
        "selected_feature_set": selected["feature_set"],
        "selected_parameters": selected["parameters"],
        "selected_decision_threshold": selected["decision_threshold"],
        "validation": selected["validation"],
        "baseline_candidate": baseline_result["candidate"],
        "candidate_results": candidate_results,
        "locked_test": test_results,
        "dataset_versions": {
            "V1": {"rows": 800, "seed": 42},
            "V2": {"rows": 400, "seed": 43},
        },
        "split_counts": {
            name: int(len(frame)) for name, frame in splits.items()
        },
        "model_path": str(model_path),
    }
    results_path = ARTIFACT_DIR / "evaluation_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=f"selected-{selected['candidate']}") as run:
        mlflow.set_tags(
            {
                "selected_candidate": selected["candidate"],
                "data_versions": ",".join(data_versions),
                "selection_split": "validation",
                "locked_test_evaluated_after_selection": "true",
            }
        )
        mlflow.log_param("selected_model", selected["model"])
        mlflow.log_param("selected_feature_set", selected["feature_set"])
        for metric_name in METRIC_NAMES:
            mlflow.log_metric(f"validation_{metric_name}", selected["validation"][metric_name])
        for version, metrics in test_results.items():
            for model_key in ("selected", "logistic_regression_baseline"):
                for metric_name in METRIC_NAMES:
                    mlflow.log_metric(
                        f"locked_test_{version}_{model_key}_{metric_name}",
                        metrics[model_key][metric_name],
                    )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(results_path))
        model_info = mlflow.sklearn.log_model(
            best_model,
            artifact_path="registered_model",
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )
        results["mlflow_run_id"] = run.info.run_id
        results["registered_model_name"] = MODEL_NAME
        results["registered_model_version"] = getattr(
            model_info, "registered_model_version", None
        )
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    evidence_path = ROOT / "mlflow_evidence" / "tracking_summary.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(
            {
                "tracking_store": "local SQLite at mlruns/mlflow.db",
                "experiment": "diagnostic-lab-turnaround",
                "candidate_runs": [
                    {
                        "candidate": item["candidate"],
                        "mlflow_run_id": item["mlflow_run_id"],
                        "validation": item["validation"],
                        "parameters": item["parameters"],
                    }
                    for item in candidate_results
                ],
                "selected_candidate": selected["candidate"],
                "selected_run_id": results["mlflow_run_id"],
                "registered_model_name": MODEL_NAME,
                "registered_model_version": results["registered_model_version"],
                "locked_test_evaluated_after_selection": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    results["mlflow_evidence_path"] = str(evidence_path)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    train_evaluate()
