import yaml
from pathlib import Path
import joblib
import os
import mlflow
import mlflow.sklearn
from src.data_load import load_data
from src.features import split_features
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main(params_path: str = "params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)
    data_path = params["data"]["processed"]
    model_params = params.get("model", {})
    n_estimators = model_params.get("n_estimators", 100)
    random_state = model_params.get("random_state", 42)
    test_size = model_params.get("test_size", 0.2)

    df = load_data(data_path)
    X, y = split_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Ensure MLflow tracks locally
    mlruns_dir = Path(os.getcwd()) / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(params.get("mlflow", {}).get("experiment_name", "default"))

    mlflow.start_run()
    mlflow.log_metric("accuracy", acc)
    try:
        mlflow.sklearn.log_model(model, artifact_path="model")
    except Exception:
        mlflow.log_metric("model_logged", 0)
    mlflow.end_run()

    # save model artifact locally for DVC tracking
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)

    # save metrics
    metrics_dir = Path("metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "metrics.yaml"
    with open(metrics_path, "w") as mf:
        yaml.safe_dump({"accuracy": float(acc)}, mf)

    print(f"Trained model saved to {model_path}")
    print(f"Metrics written to {metrics_path}")


if __name__ == "__main__":
    main()
