import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df):
    # Convert categorical columns into numbers
    for col in df.select_dtypes(include='object'):
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

    return df