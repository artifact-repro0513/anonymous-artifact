from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from configs.paths import MODELS_DIR, OUTPUTS_DIR
from src.data.io import read_csv
from src.utils.features import FEATURE_COLUMNS


def predict_reliability(
    model_name: str = "hgbr",
    input_file: str = "teacher_test_reliability.csv",
    output_file: str = "test_reliability.csv",
) -> pd.DataFrame:
    print("Predicting surrogate reliability on TEST")

    model_path = MODELS_DIR / f"surrogate_model_{model_name}.joblib"
    df = read_csv(OUTPUTS_DIR / input_file)

    # 与 train_surrogate.py 保持一致
    extra_cols = ["p_max", "margin", "entropy", "pred_class"]
    available_extra_cols = [c for c in extra_cols if c in df.columns]

    feat_cols = FEATURE_COLUMNS + available_extra_cols

    missing_cols = [c for c in feat_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for prediction: {missing_cols}")

    X = df[feat_cols].values.astype(np.float32)

    model = joblib.load(model_path)
    pred = model.predict(X)

    out_df = df.copy()
    out_df["surrogate_reliability"] = pred

    save_path = OUTPUTS_DIR / output_file
    out_df.to_csv(save_path, index=False)

    print("Model loaded from:", model_path)
    print("Feature columns used:", feat_cols)
    print("Test reliability saved:", save_path)

    return out_df