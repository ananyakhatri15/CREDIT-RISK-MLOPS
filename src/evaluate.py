from src.data_load import load_data, save_processed
from src.preprocess import preprocess
from src.features import split_features


def run_pipeline(data_path: str = "data/raw/german_credit_data.csv"):
	df = load_data(data_path)
	df = preprocess(df)
	# persist processed data for reproducibility / DVC
	save_processed(df, out_path="data/processed/processed.csv")
	X, y = split_features(df)
	# Import train_model here to avoid importing heavy ML dependencies at module import time
	from src.train import train_model
	accuracy = train_model(X, y)
	print("Model Accuracy:", accuracy)
	return accuracy


if __name__ == "__main__":
	run_pipeline()