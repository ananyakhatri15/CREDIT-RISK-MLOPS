def split_features(df):
    # Separate features and target
    X = df.drop("Risk", axis=1)
    y = df["Risk"]
    return X, y