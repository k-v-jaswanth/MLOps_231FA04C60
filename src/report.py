"""Create a concise PDF report from the recorded experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

ROOT = Path(__file__).resolve().parents[1]


def create_report(results_path: Path | None = None, output_path: Path | None = None) -> Path:
    results_path = results_path or ROOT / "artifacts" / "evaluation_results.json"
    output_path = output_path or ROOT / "reports" / "diagnostic_lab_mlop_report.pdf"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    api_outputs_path = ROOT / "artifacts" / "api_demo_outputs.json"
    api_outputs = (
        json.loads(api_outputs_path.read_text(encoding="utf-8"))
        if api_outputs_path.is_file()
        else []
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenteredTitle", parent=styles["Title"], alignment=TA_CENTER))
    document = SimpleDocTemplate(
        str(output_path), pagesize=letter, rightMargin=0.6 * inch, leftMargin=0.6 * inch
    )
    story = [
        Paragraph("Diagnostic Laboratory Turnaround Delay Prediction", styles["CenteredTitle"]),
        Paragraph("MLOps experiment and evaluation report", styles["Heading2"]),
        Paragraph(
            "Objective: predict whether a new routine or urgent sample will miss its "
            "promised turnaround deadline using only information available at receipt.",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        Paragraph("Architecture", styles["Heading1"]),
        Paragraph(
            "Deterministic synthetic V1/V2 generation -> versioned raw CSVs -> fixed "
            "train/validation/locked-test partitions -> shared feature engineering and "
            "training-fitted scaling -> validation-only candidate selection -> MLflow "
            "tracking/model registry -> frozen joblib pipeline -> FastAPI and batch CLI. "
            "Prefect orchestrates generation, feature-store creation, training, and report "
            "creation; GitHub Actions validates API inputs and runs tests.",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        Paragraph("Data versions and workflow evidence", styles["Heading1"]),
        Paragraph(
            "V1: 800 records (seed 42); V2: 400 shifted-condition records (seed 43). "
            "Each version is split 60/20/20 with seed 21. Combined partition counts: "
            + escape(json.dumps(results["split_counts"]))
            + ". Feature store includes workload_per_staff and "
            "queue_availability_pressure. Identifier, target and simulation noise are "
            "excluded from model inputs.",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        Paragraph("Validation model comparison", styles["Heading1"]),
    ]
    comparison_data = [
        [
            "Candidate",
            "Feature set",
            "Threshold",
            "Macro F1",
            "Precision",
            "Recall",
            "Accuracy",
        ]
    ]
    for candidate in results["candidate_results"]:
        metrics = candidate["validation"]
        comparison_data.append(
            [
                candidate["model"],
                candidate["feature_set"],
                f'{candidate["decision_threshold"]:.2f}',
                f'{metrics["macro_f1"]:.3f}',
                f'{metrics["precision"]:.3f}',
                f'{metrics["recall"]:.3f}',
                f'{metrics["accuracy"]:.3f}',
            ]
        )
    table = Table(comparison_data, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f7")]),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 8),
            Paragraph(
                f"Selected using validation macro F1: <b>{escape(results['selected_candidate'])}</b> "
                f"(feature set: {escape(results['selected_feature_set'])}). "
                f"Validation-calibrated decision threshold: "
                f"{results['selected_decision_threshold']:.2f}. "
                f"MLflow run: {escape(results.get('mlflow_run_id', 'not recorded'))}.",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("Locked test results", styles["Heading1"]),
            Paragraph(
                "The locked test set was not used for feature/model selection or tuning. "
                "Confusion matrices use label order [0, 1] (rows=true, columns=predicted).",
                styles["BodyText"],
            ),
        ]
    )
    test_data = [
        ["Subset", "Model", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion matrix"]
    ]
    for subset, metrics in results["locked_test"].items():
        for model_key, display in (
            ("selected", "Selected"),
            ("logistic_regression_baseline", "Logistic baseline"),
        ):
            item = metrics[model_key]
            test_data.append(
                [
                    subset,
                    display,
                    f'{item["macro_f1"]:.3f}',
                    f'{item["precision"]:.3f}',
                    f'{item["recall"]:.3f}',
                    f'{item["accuracy"]:.3f}',
                    str(item["confusion_matrix"]),
                ]
            )
    test_table = Table(test_data, repeatRows=1, hAlign="LEFT")
    test_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f7")]),
            ]
        )
    )
    story.extend(
        [
            test_table,
            Spacer(1, 12),
            Paragraph("Serving and API contract", styles["Heading1"]),
            Paragraph(
                "FastAPI exposes GET /health and POST /predict. The response includes a "
                "binary prediction and the human-readable result “Deadline at Risk” or "
                "“On Schedule”. Negative sample counts and analyzer availability above "
                "100% are rejected by request validation (HTTP 422). scripts/demo_api.py "
                "runs two valid requests and one invalid request using FastAPI TestClient; "
                "the API demonstration is reproducible and does not use Swagger UI. "
                "CI configuration is .github/workflows/ci.yml, with API valid/invalid tests "
                "in tests/test_api.py.",
                styles["BodyText"],
            ),
        ]
    )
    if api_outputs:
        story.extend(
            [
                Spacer(1, 8),
                Paragraph("API demonstration outputs", styles["Heading2"]),
            ]
        )
        for index, output in enumerate(api_outputs, start=1):
            story.append(
                Paragraph(
                    f"Request {index}: HTTP {output['status_code']} - "
                    f"{escape(json.dumps(output['response']))}",
                    styles["BodyText"],
                )
            )
    document.build(story)
    return output_path
