from pathlib import Path
import json
import sys
import time

import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

try:
    from federated.reliability import compute_hash_classaware_reliability
except ModuleNotFoundError:
    from reliability import compute_hash_classaware_reliability
from src.utils.overhead import ensure_dir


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


def train_and_split(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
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

    return model, scaler, X_train_scaled, X_val_scaled, y_train, y_val


def compute_classaware_reliability(
    X_train_scaled,
    y_train,
    X_val_scaled,
    val_pred,
    k=10
):
    return compute_hash_classaware_reliability(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_query_scaled=X_val_scaled,
        query_pred=val_pred,
        k=k,
    )


def build_surrogate_dataset():
    clients = load_clients()

    X_all = []
    R_all = []
    client_logs = []

    print("Building hash-based class-aware surrogate dataset")
    print("=" * 60)

    total_start = time.perf_counter()

    for c in clients:
        start_client = time.perf_counter()

        model, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
            c["X"], c["y"]
        )

        val_pred = model.predict(X_val_scaled)

        reliability = compute_classaware_reliability(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            X_val_scaled=X_val_scaled,
            val_pred=val_pred,
            k=10
        )

        X_all.append(X_val_scaled)
        R_all.append(reliability)

        elapsed_client = time.perf_counter() - start_client

        client_logs.append({
            "client_id": int(c["client_id"]),
            "client_name": c["name"],
            "n_samples_added": int(len(reliability)),
            "compute_time_sec": float(elapsed_client)
        })

        print(f"Client {c['client_id']} added {len(reliability)} samples | time={elapsed_client:.4f} sec")

    X_all = np.vstack(X_all)
    R_all = np.concatenate(R_all)
    total_elapsed = time.perf_counter() - total_start

    return X_all, R_all, client_logs, total_elapsed


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    overhead_dir = project_root / "results" / "tables" / "overhead"
    ensure_dir(overhead_dir)

    X_all, R_all, client_logs, total_elapsed = build_surrogate_dataset()

    print("\nGlobal surrogate dataset")
    print("X shape:", X_all.shape)
    print("R shape:", R_all.shape)
    print("R min:", float(R_all.min()))
    print("R max:", float(R_all.max()))

    payload = {
        "stage": "build_surrogate_dataset",
        "compute_time_sec": float(total_elapsed),
        "upload_bytes": 0,
        "download_bytes": 0,
        "total_comm_bytes": 0,
        "n_clients": int(len(client_logs)),
        "n_total_samples": int(len(R_all)),
        "n_features": int(X_all.shape[1]),
        "client_logs": client_logs
    }

    with open(overhead_dir / "surrogate_dataset_overhead.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved surrogate dataset overhead.")
    print(payload)
