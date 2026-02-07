import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model(X, y):
    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Start MLflow experiment
    mlflow.start_run()

    # Model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # Predictions
    preds = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, preds)

    # Log to MLflow
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")

    mlflow.end_run()

    return acc