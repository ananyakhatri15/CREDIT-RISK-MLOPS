from pathlib import Path
import yaml
from src.data_load import load_data, save_processed
from src.preprocess import preprocess


def main(params_path: str = "params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)
    raw_path = params["data"]["raw"]
    processed_path = params["data"]["processed"]

    df = load_data(raw_path)
    df = preprocess(df)
    save_processed(df, processed_path)
    print(f"Saved processed data to {processed_path}")


if __name__ == "__main__":
    main()
