from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from federated.datasets import load_clients  # noqa: E402
from federated.evaluate_federated_surrogate import SurrogateMLP, predict_surrogate  # noqa: E402
from federated.reliability import compute_hash_classaware_reliability  # noqa: E402


SEEDS = [42, 43, 44, 45, 46]
SCENARIOS = [
    ("chuc", "CHUC label-skew"),
    ("support2", "SUPPORT2 label-skew"),
]


def safe_auroc(errors: np.ndarray, reliability: np.ndarray) -> float:
    if len(np.unique(errors)) < 2:
        return float("nan")
    return float(roc_auc_score(errors, -reliability))


def safe_auprc(errors: np.ndarray, reliability: np.ndarray) -> float:
    if len(np.unique(errors)) < 2:
        return float("nan")
    return float(average_precision_score(errors, -reliability))


def safe_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        pearson = float("nan")
        spearman = float("nan")
    else:
        pearson = float(pearsonr(y_true, y_pred)[0])
        spearman = float(spearmanr(y_true, y_pred)[0])
    if len(y_true) < 2 or np.std(y_true) == 0:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))
    return {
        "R2": r2,
        "Pearson": pearson,
        "Spearman": spearman,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def train_and_split(X: np.ndarray, y: np.ndarray, seed: int):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=seed,
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_train_scaled = scaler.fit_transform(X_train_imputed).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_imputed).astype(np.float32)
    model = LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
    model.fit(X_train_scaled, y_train)
    return model, X_train_scaled, X_val_scaled, y_train, y_val


def load_surrogate_model(model_path: Path, device: str) -> SurrogateMLP:
    checkpoint = torch.load(model_path, map_location=device)
    model = SurrogateMLP(input_dim=checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def model_suffix(scenario_suffix: str, seed: int) -> str:
    return scenario_suffix if seed == 42 else f"{scenario_suffix}_seed{seed}"


def analyze_one(dataset: str, label: str, seed: int, device: str) -> list[dict]:
    clients, spec = load_clients(
        dataset=dataset,
        partition="label_skew",
        n_clients=4,
        feature_column=None,
        seed=seed,
    )
    suffix = model_suffix(spec.suffix, seed)
    model_path = (
        PROJECT_ROOT
        / "artifacts"
        / "models"
        / f"surrogate_model_mlp_fedavg_classaware_{suffix}.pt"
    )
    surrogate_model = load_surrogate_model(model_path, device=device)

    rows = []
    for client in clients:
        base_model, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
            client["X"],
            client["y"],
            seed,
        )
        preds = base_model.predict(X_val_scaled)
        errors = (preds != y_val).astype(np.int64)
        teacher = compute_hash_classaware_reliability(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            X_query_scaled=X_val_scaled,
            query_pred=preds,
            k=10,
            postprocess=True,
        ).astype(np.float32)
        surrogate = predict_surrogate(surrogate_model, X_val_scaled, device=device).astype(np.float32)
        approx = safe_regression_metrics(teacher, surrogate)
        rows.append(
            {
                "dataset": dataset,
                "scenario": label,
                "seed": seed,
                "client_id": int(client["client_id"]),
                "client": client["name"],
                "n_client": int(len(client["y"])),
                "positive_rate_client": float(np.mean(client["y"])),
                "n_eval": int(len(y_val)),
                "positive_rate_eval": float(np.mean(y_val)),
                "n_errors_eval": int(errors.sum()),
                "error_rate_eval": float(errors.mean()),
                "teacher_AUROC": safe_auroc(errors, teacher),
                "surrogate_AUROC": safe_auroc(errors, surrogate),
                "teacher_AUPRC": safe_auprc(errors, teacher),
                "surrogate_AUPRC": safe_auprc(errors, surrogate),
                "R2": approx["R2"],
                "Pearson": approx["Pearson"],
                "Spearman": approx["Spearman"],
                "MAE": approx["MAE"],
                "RMSE": approx["RMSE"],
            }
        )
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [
        "n_client",
        "positive_rate_client",
        "n_eval",
        "positive_rate_eval",
        "error_rate_eval",
        "teacher_AUROC",
        "surrogate_AUROC",
        "teacher_AUPRC",
        "surrogate_AUPRC",
        "R2",
        "Pearson",
        "Spearman",
        "MAE",
        "RMSE",
    ]
    summary = (
        df.groupby(["dataset", "scenario", "client_id"], sort=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns
    ]
    return summary


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: list[dict] = []
    for dataset, label in SCENARIOS:
        for seed in SEEDS:
            rows.extend(analyze_one(dataset, label, seed, device))

    output_dir = PROJECT_ROOT / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(rows)
    summary = summarize(rows)

    per_seed_path = output_dir / "label_skew_client_diagnostics_per_seed.csv"
    summary_path = output_dir / "label_skew_client_diagnostics_summary.csv"
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n[Label-Skew Client Diagnostics Summary]")
    cols = [
        "dataset",
        "client_id",
        "n_client_mean",
        "positive_rate_client_mean",
        "teacher_AUROC_mean",
        "surrogate_AUROC_mean",
        "R2_mean",
    ]
    print(summary[cols].to_string(index=False))
    print(f"\nSaved per-seed: {per_seed_path}")
    print(f"Saved summary : {summary_path}")


if __name__ == "__main__":
    main()
