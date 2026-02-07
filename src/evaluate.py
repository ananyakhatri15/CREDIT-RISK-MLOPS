from src.data_load import load_data
from src.preprocess import preprocess
from src.features import split_features
from src.train import train_model

# Pipeline execution
df = load_data("data/raw/credit_data.csv")
df = preprocess(df)
X, y = split_features(df)
accuracy = train_model(X, y)

print("Model Accuracy:", accuracy)