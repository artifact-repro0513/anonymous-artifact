from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from configs.paths import OUTPUTS_DIR, RESULTS_DIR
from src.data.io import read_csv, save_json, save_csv


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _evaluate_one_method(error_label: np.ndarray, reliability_score: np.ndarray) -> dict:
    """
    输入的是 reliability score：
    数值越大，表示越可靠

    转成 error score：
    数值越大，表示越像错误样本
    """
    error_score = -reliability_score

    return {
        "AUROC": _safe_auroc(error_label, error_score),
        "AUPRC": _safe_auprc(error_label, error_score),
    }


def evaluate_error_detection(
    prediction_csv: str | Path = OUTPUTS_DIR / "prediction_test.csv",
    surrogate_csv: str | Path = OUTPUTS_DIR / "test_reliability.csv",
    teacher_csv: str | Path = OUTPUTS_DIR / "teacher_test_reliability.csv",
    json_output_name: str = "error_detection_metrics.json",
    csv_output_name: str = "error_detection_metrics.csv",
):
    """
    Compare error detection performance of:
    1) p_max
    2) teacher_reliability
    3) surrogate_reliability
    """

    prediction_df = read_csv(prediction_csv)
    surrogate_df = read_csv(surrogate_csv)
    teacher_df = read_csv(teacher_csv)

    required_pred_cols = ["y_true", "y_pred", "p_max"]
    required_sur_cols = ["surrogate_reliability"]
    required_teacher_cols = ["teacher_reliability"]

    missing_pred = [c for c in required_pred_cols if c not in prediction_df.columns]
    missing_sur = [c for c in required_sur_cols if c not in surrogate_df.columns]
    missing_teacher = [c for c in required_teacher_cols if c not in teacher_df.columns]

    if missing_pred:
        raise ValueError(f"Missing columns in prediction file: {missing_pred}")
    if missing_sur:
        raise ValueError(f"Missing columns in surrogate file: {missing_sur}")
    if missing_teacher:
        raise ValueError(f"Missing columns in teacher file: {missing_teacher}")

    n_pred = len(prediction_df)
    n_sur = len(surrogate_df)
    n_teacher = len(teacher_df)

    if not (n_pred == n_sur == n_teacher):
        raise ValueError(
            f"Row mismatch: prediction={n_pred}, surrogate={n_sur}, teacher={n_teacher}"
        )

    y_true = prediction_df["y_true"].to_numpy()
    y_pred = prediction_df["y_pred"].to_numpy()
    p_max = prediction_df["p_max"].to_numpy(dtype=float)

    surrogate_reliability = surrogate_df["surrogate_reliability"].to_numpy(dtype=float)
    teacher_reliability = teacher_df["teacher_reliability"].to_numpy(dtype=float)

    error_label = (y_true != y_pred).astype(int)

    # p_max 本身就是“越大越可靠”，因此也统一作为 reliability score 处理
    results = {
        "p_max": _evaluate_one_method(error_label, p_max),
        "teacher_reliability": _evaluate_one_method(error_label, teacher_reliability),
        "surrogate_reliability": _evaluate_one_method(error_label, surrogate_reliability),
        "summary": {
            "n_samples": int(len(error_label)),
            "n_errors": int(error_label.sum()),
            "error_rate": float(error_label.mean()),
        },
    }

    # 保存 json
    json_out_path = OUTPUTS_DIR / json_output_name
    save_json(results, json_out_path)

    # 保存 csv 表格
    rows = [
        {
            "method": "p_max",
            "AUROC": results["p_max"]["AUROC"],
            "AUPRC": results["p_max"]["AUPRC"],
        },
        {
            "method": "teacher_reliability",
            "AUROC": results["teacher_reliability"]["AUROC"],
            "AUPRC": results["teacher_reliability"]["AUPRC"],
        },
        {
            "method": "surrogate_reliability",
            "AUROC": results["surrogate_reliability"]["AUROC"],
            "AUPRC": results["surrogate_reliability"]["AUPRC"],
        },
    ]
    result_df = pd.DataFrame(rows)

    csv_out_path = OUTPUTS_DIR / csv_output_name
    save_csv(result_df, csv_out_path)

    # 可选：再存一份到 results/tables
    results_table_path = RESULTS_DIR / "tables" / "centralized_error_detection_comparison.csv"
    save_csv(result_df, results_table_path)

    print("\n[Error Detection Comparison]")
    print(result_df.to_string(index=False))

    print("\nSummary:")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))

    print("\nSaved JSON :", json_out_path)
    print("Saved CSV  :", csv_out_path)
    print("Saved Table:", results_table_path)

    return results