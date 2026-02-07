import yaml
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score
from src.data_load import load_data
from src.features import split_features


def main(params_path: str = "params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)
    data_path = params["data"]["processed"]

    df = load_data(data_path)
    X, y = split_features(df)

    model_path = Path("models") / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")
    model = joblib.load(model_path)

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    print(f"Evaluation accuracy on full set: {acc}")

    # save evaluation
    eval_dir = Path("evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_path = eval_dir / "evaluation.yaml"
    with open(eval_path, "w") as ef:
        yaml.safe_dump({"accuracy": float(acc)}, ef)
    print(f"Saved evaluation to {eval_path}")


if __name__ == "__main__":
    main()
