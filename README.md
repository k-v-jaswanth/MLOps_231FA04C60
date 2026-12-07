# Diagnostic Laboratory Turnaround Delay Prediction

Reproducible MLOps project for predicting whether a newly received laboratory
sample will miss its promised turnaround deadline.

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m src.generate_data
python -m src.pipeline
pytest -q
```

The Prefect flow runs data generation, feature-store creation, train/validation
selection, locked-test evaluation, MLflow tracking/model registration, API
demonstrations, and PDF report generation. The final model is selected using
validation macro F1 only.

To serve the frozen model:

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
python scripts/demo_api.py
```

Or score an input CSV:

```powershell
python predict.py --input data\inference_example.csv --output predictions.csv
```

The input CSV must contain all eight predictor columns. `record_id` is optional
and is copied to the output; absent IDs are generated. Output columns are
`record_id,prediction`, where prediction is 0 or 1.

## Data and leakage controls

`src/generate_data.py` deterministically writes V1 (800 rows, seed 42) and V2
(400 rows, seed 43) with the specified distributions and independently sampled
label noise. V2 applies the four specified seasonal-surge draw ranges. Each
version is split independently with seed 21 into train/validation/locked-test
partitions (60/20/20). The version and partition are metadata only.

The reusable feature transformer derives `workload_per_staff` and
`queue_availability_pressure` from predictors, without using the target, latent
noise, or simulation equation. The feature-store CSV is an inference-ready
copy with derived columns; training and API inference both use the same
scikit-learn pipeline transformer. Scaling is fitted only on training rows.

## Modeling and evaluation

The model comparison evaluates Logistic Regression, Random Forest, and
Gradient Boosting with two predictor/derived-feature combinations. Random
Forest hyperparameters are tuned using training-only cross-validation. Candidate
selection uses pooled validation macro F1; decision thresholds are calibrated
on validation data only, and the locked test set is read only after selection.
MLflow logs dataset versions, parameters, validation metrics,
and artifacts, and registers the selected pipeline as
`LabTurnaroundDelayClassifier`.

The generated report includes architecture, experiment and locked-test
comparisons, flow/CI evidence, and API demonstration outputs. The local MLflow
tracking database and artifacts are stored under `mlruns/`.

## API

- `GET /health`
- `POST /predict`: accepts one sample and returns `Deadline at Risk` or
  `On Schedule`, plus its binary prediction.
- Input validation rejects negative `pending_samples` and
  `analyzer_availability` above 100 (and validates the other documented ranges).

## CI

GitHub Actions installs project requirements, runs valid and invalid input
tests, and runs the full focused test suite on pushes and pull requests.

## Repository submission

Repository: https://github.com/k-v-jaswanth/MLOps_231FA04C60
