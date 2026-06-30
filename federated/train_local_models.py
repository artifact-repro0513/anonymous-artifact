from pathlib import Path
import json
import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.utils.overhead import OverheadTracker, ensure_dir


feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit',
    'hemoglobin', 'leucocitos', 'lymphocytes', 'urea',
    'creatinine', 'platelets', 'diuresis', 'SBP', 'DBP',
    'glasgowScale_missing'
]

label_col = "outcomeType"


def load_clients():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "federated"

    files = sorted(data_dir.glob("*.csv"))

    clients = []

    for cid, f in enumerate(files):
        df = pd.read_csv(f)

        X = df[feature_cols].values
        y = df[label_col].values

        clients.append({
            "client_id": cid,
            "name": f.stem,
            "X": X,
            "y": y
        })

    return clients


def train_local_model_with_split(X, y, test_size=0.2, random_state=42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs"
    )

    model.fit(X_train_scaled, y_train)

    train_probs = model.predict_proba(X_train_scaled)[:, 1]
    train_preds = model.predict(X_train_scaled)

    val_probs = model.predict_proba(X_val_scaled)[:, 1]
    val_preds = model.predict(X_val_scaled)

    metrics = {
        "train_acc": accuracy_score(y_train, train_preds),
        "train_auc": roc_auc_score(y_train, train_probs),
        "val_acc": accuracy_score(y_val, val_preds),
        "val_auc": roc_auc_score(y_val, val_probs),
        "n_train": len(y_train),
        "n_val": len(y_val),
    }

    split_data = {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
    }

    return model, scaler, metrics, split_data


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    overhead_dir = project_root / "results" / "tables" / "overhead"
    ensure_dir(overhead_dir)

    tracker = OverheadTracker(experiment_name="without_surrogate_main_stage")

    clients = load_clients()

    print("Training local models with train/val split")
    print("=" * 60)

    client_logs = []

    total_start = time.perf_counter()

    for c in clients:
        start_client = time.perf_counter()
        model, scaler, metrics, split_data = train_local_model_with_split(c["X"], c["y"])
        elapsed_client = time.perf_counter() - start_client

        tracker.log_round(
            round_idx=c["client_id"] + 1,
            compute_time_sec=elapsed_client,
            upload_bytes=0,
            download_bytes=0,
            extra={
                "client_id": int(c["client_id"]),
                "client_name": c["name"],
                "n_train": int(metrics["n_train"]),
                "n_val": int(metrics["n_val"]),
                "train_acc": float(metrics["train_acc"]),
                "train_auc": float(metrics["train_auc"]),
                "val_acc": float(metrics["val_acc"]),
                "val_auc": float(metrics["val_auc"]),
            }
        )

        client_logs.append({
            "client_id": int(c["client_id"]),
            "client_name": c["name"],
            "compute_time_sec": float(elapsed_client),
            **metrics
        })

        print(f"Client {c['client_id']} | {c['name']}")
        print(f"Train samples: {metrics['n_train']} | Val samples: {metrics['n_val']}")
        print(f"Train ACC: {metrics['train_acc']:.4f} | Train AUROC: {metrics['train_auc']:.4f}")
        print(f"Val   ACC: {metrics['val_acc']:.4f} | Val   AUROC: {metrics['val_auc']:.4f}")
        print(f"Compute time: {elapsed_client:.4f} sec")
        print("-" * 60)

    total_elapsed = time.perf_counter() - total_start
    tracker.set_extra_info("n_clients", len(clients))
    tracker.set_extra_info("total_wall_time_sec", float(total_elapsed))
    tracker.set_extra_info("communication_note", "Current baseline is local main-model training only, so communication is set to zero.")

    tracker.save_json(overhead_dir / "without_surrogate_overhead.json")
    tracker.save_round_csv(overhead_dir / "without_surrogate_rounds.csv")

    with open(overhead_dir / "without_surrogate_client_metrics.json", "w", encoding="utf-8") as f:
        json.dump(client_logs, f, indent=2)

    print("\nSaved baseline overhead logs.")
    print(tracker.summary())