import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import yaml


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Convert categorical columns into numbers
    for col in df.select_dtypes(include='object'):
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

    return df


def main(params_path: str = "params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)
    # this main is kept for direct execution compatibility
    raw = params["data"]["raw"]
    processed = params["data"]["processed"]
    from src.data_load import load_data, save_processed

    df = load_data(raw)
    df = preprocess(df)
    save_processed(df, processed)
    print(f"Saved processed data to {processed}")


if __name__ == "__main__":
    main()