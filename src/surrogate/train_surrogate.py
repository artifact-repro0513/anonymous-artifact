from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from configs.paths import MODELS_DIR, OUTPUTS_DIR
from src.data.io import read_csv, save_json
from src.utils.common import set_seed
from src.utils.features import FEATURE_COLUMNS


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pearson = float(pearsonr(y_true, y_pred)[0])
    spearman = float(spearmanr(y_true, y_pred).correlation)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "pearson": pearson,
        "spearman": spearman,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def train_surrogate_model(
    target_col: str = "teacher_reliability",
    seed: int = 42,
    test_size: float = 0.2,
):
    set_seed(seed)

    df = read_csv(OUTPUTS_DIR / "dataset_with_teacher.csv")

    # 这些是你在 build_teacher.py 中新加入的特征
    extra_cols = ["p_max", "margin", "entropy", "pred_class"]

    # 只保留当前 df 中实际存在的列，避免报错
    available_extra_cols = [c for c in extra_cols if c in df.columns]

    feat_cols = FEATURE_COLUMNS + available_extra_cols

    missing_cols = [c for c in FEATURE_COLUMNS + [target_col] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # =========================
    # X: surrogate 输入特征
    # =========================
    X = df[feat_cols].values.astype(np.float32)

    # =========================
    # y_raw: 原始 teacher reliability
    # y: rank transform 后归一化到 [0, 1]
    # =========================
    y_raw = df[target_col].values.astype(np.float32)

    ranks = pd.Series(y_raw).rank(method="average").values.astype(np.float32)
    y = ranks / float(len(ranks))

    print("Surrogate features:", len(feat_cols))
    print("Surrogate feature columns:", feat_cols)
    print("Target column:", target_col)
    print("Training target: rank-normalized teacher reliability")
    print("Total samples:", len(df))

    indices = np.arange(len(df))

    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X,
        y,
        indices,
        test_size=test_size,
        random_state=seed,
    )

    model = HistGradientBoostingRegressor(
        max_iter=600,
        learning_rate=0.03,
        max_depth=8,
        min_samples_leaf=10,
        l2_regularization=0.1,
        random_state=seed,
    )

    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)

    metrics = compute_regression_metrics(y_val, y_val_pred)
    metrics["model"] = "hgbr"
    metrics["n_train"] = int(len(X_train))
    metrics["n_val"] = int(len(X_val))
    metrics["n_features"] = int(X.shape[1])
    metrics["target_transform"] = "rank_normalized"
    metrics["feature_columns"] = feat_cols

    model_path = MODELS_DIR / "surrogate_model_hgbr.joblib"
    metrics_path = OUTPUTS_DIR / "surrogate_metrics_hgbr.json"
    val_pred_path = OUTPUTS_DIR / "surrogate_val_predictions.csv"

    joblib.dump(model, model_path)
    save_json(metrics, metrics_path)

    val_df = pd.DataFrame(
        {
            "teacher_reliability_raw": y_raw[idx_val],
            "teacher_reliability_rank": y_val,
            "surrogate_prediction": y_val_pred,
        }
    )
    val_df.to_csv(val_pred_path, index=False)

    print("Surrogate model saved to:", model_path)
    print("Metrics saved to        :", metrics_path)
    print("Val predictions saved to:", val_pred_path)
    print("Validation metrics:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    return model, metrics