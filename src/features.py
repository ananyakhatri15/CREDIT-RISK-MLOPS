def split_features(df):
    # Separate features and target
    # dataset target column is named 'kredit'
    target_col = "kredit"
    if target_col not in df.columns:
        raise KeyError(f"Expected target column '{target_col}' not found in DataFrame")
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y