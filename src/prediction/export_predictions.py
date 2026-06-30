from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from configs.paths import RAW_DATA_DIR, OUTPUTS_DIR
from src.data.io import read_csv, save_csv
from src.utils.features import BASE_FEATURE_COLUMNS, LABEL_COLUMN


def export_predictions(
    train_csv=RAW_DATA_DIR / "trainData_cleaned.csv",
    test_csv=RAW_DATA_DIR / "testData_cleaned.csv",
    output_name: str = "prediction_test.csv",
):
    """
    Train a simple classifier on raw features and export test predictions.
    Output columns:
    - y_true
    - y_pred
    - p_max
    """

    train_df = read_csv(train_csv)
    test_df = read_csv(test_csv)

    feat_cols = BASE_FEATURE_COLUMNS
    label_col = LABEL_COLUMN

    missing_train = [c for c in feat_cols + [label_col] if c not in train_df.columns]
    missing_test = [c for c in feat_cols + [label_col] if c not in test_df.columns]

    if missing_train:
        raise ValueError(f"Missing required columns in train data: {missing_train}")
    if missing_test:
        raise ValueError(f"Missing required columns in test data: {missing_test}")

    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df[label_col].to_numpy()

    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df[label_col].to_numpy()

    clf = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)
    p_max = prob.max(axis=1)

    out_df = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred": y_pred,
            "p_max": p_max,
        }
    )

    out_path = OUTPUTS_DIR / output_name
    save_csv(out_df, out_path)

    print("Prediction file saved:", out_path)
    print("Samples:", len(out_df))

    return out_df