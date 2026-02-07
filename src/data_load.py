import pandas as pd

def load_data(path):
    # Read CSV file into DataFrame
    df = pd.read_csv(path)
    return df