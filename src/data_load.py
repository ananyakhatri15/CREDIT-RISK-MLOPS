import pandas as pd
from pathlib import Path


def load_data(path: str = "data/raw/german_credit_data.csv") -> pd.DataFrame:
	"""Load CSV data from given path and return a DataFrame."""
	path = Path(path)
	if not path.exists():
		raise FileNotFoundError(f"Data file not found: {path}")
	return pd.read_csv(path)


def save_processed(df: pd.DataFrame, out_path: str = "data/processed/processed.csv") -> None:
	"""Save processed DataFrame to disk, creating parent dirs if needed."""
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(out_path, index=False)