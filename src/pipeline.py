"""Prefect workflow for generation, features, training/evaluation, and reporting."""

from __future__ import annotations

from pathlib import Path

from prefect import flow, task

from src.features import build_feature_store
from src.generate_data import write_datasets
from src.report import create_report
from src.train import train_evaluate

ROOT = Path(__file__).resolve().parents[1]


@task(name="generate-versioned-datasets")
def generate_task() -> dict[str, str]:
    return {version: str(path) for version, path in write_datasets().items()}


@task(name="build-reusable-feature-store")
def feature_store_task(paths: dict[str, str]) -> str:
    output = ROOT / "data" / "processed" / "feature_store.csv"
    build_feature_store(paths, output)
    return str(output)


@task(name="train-select-and-evaluate")
def train_task() -> dict:
    return train_evaluate()


@task(name="build-pdf-report")
def report_task() -> str:
    return str(create_report())


@task(name="demonstrate-api")
def api_demo_task() -> str:
    from scripts.demo_api import run_demo

    return run_demo()


@flow(name="diagnostic-lab-turnaround-mlops")
def run_pipeline() -> dict[str, str]:
    datasets = generate_task()
    feature_store = feature_store_task(datasets)
    results = train_task()
    api_outputs = api_demo_task()
    report = report_task()
    return {
        "feature_store": feature_store,
        "selected_candidate": results["selected_candidate"],
        "api_outputs": api_outputs,
        "report": report,
    }


if __name__ == "__main__":
    print(run_pipeline())
