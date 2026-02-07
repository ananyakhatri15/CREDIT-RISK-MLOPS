# Credit Risk MLOps

This repository implements an automated ML pipeline for predicting credit risk using the German Credit dataset.

One-command pipeline (DVC):

```bash
dvc repro
```

Pipeline stages (DVC):
- `preprocess` — load raw CSV, preprocess, write `data/processed/processed.csv`
- `train` — train model, log to MLflow, write `models/model.joblib` and `metrics/metrics.yaml`
- `evaluate` — evaluate model and write `evaluation/evaluation.yaml`

Parameters are controlled from `params.yaml`.

Run locally without DVC:

```bash
python -m src.stages.preprocess
python -m src.stages.train_stage
python -m src.stages.evaluate_stage
```

MLflow UI:

```bash
# from repo root
mlflow ui --backend-store-uri file://$(pwd)/mlruns
```

Files of interest:
- `params.yaml` — pipeline and model parameters
- `dvc.yaml` — DVC pipeline definition
- `src/stages/` — stage entrypoints
- `src/` — modular code for data loading, preprocessing, features, training
