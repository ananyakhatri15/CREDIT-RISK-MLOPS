import mlflow
import mlflow.sklearn
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model(X, y):
    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Ensure MLflow uses a local file-based tracking URI to avoid remote artifact issues
    mlruns_dir = Path(os.getcwd()) / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    # Use a proper file URI on all platforms
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    # Ensure an experiment exists and start the run
    mlflow.set_experiment("default")
    mlflow.start_run()

    # Model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # Predictions
    preds = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, preds)

    # Log to MLflow (wrap model logging to avoid failing the training if artifact store misconfigures)
    mlflow.log_metric("accuracy", acc)
    try:
        mlflow.sklearn.log_model(model, "model")
    except Exception:
        # If model logging fails (e.g., misconfigured remote store), continue without aborting training
        mlflow.log_metric("model_logged", 0)

    mlflow.end_run()

    return acc