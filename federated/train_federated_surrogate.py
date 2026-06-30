from pathlib import Path
import argparse
import json
import copy
import random
import sys
import time

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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
from federated.datasets import load_clients as load_experiment_clients
from src.utils.overhead import OverheadTracker, get_model_nbytes, get_state_dict_nbytes, ensure_dir


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a federated MLP surrogate for hash-based reliability."
    )
    parser.add_argument("--dataset", choices=["native", "chuc", "support2"], default="native")
    parser.add_argument(
        "--partition",
        choices=["native", "iid", "label_skew", "feature_skew"],
        default="native",
    )
    parser.add_argument("--feature-column", default=None)
    parser.add_argument("--n-clients", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-skew-alpha", type=float, default=0.4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    return parser.parse_args()


def train_and_split(X, y, test_size=0.2, random_state=42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_train_scaled = scaler.fit_transform(X_train_imputed).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_imputed).astype(np.float32)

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


def build_local_surrogate_dataset(client):
    X = client["X"]
    y = client["y"]

    clf, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(X, y)
    val_pred = clf.predict(X_val_scaled)

    reliability = compute_classaware_reliability(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_val_scaled=X_val_scaled,
        val_pred=val_pred,
        k=10
    )

    return {
        "client_id": client["client_id"],
        "name": client["name"],
        "X_sur": X_val_scaled.astype(np.float32),
        "R_sur": reliability.astype(np.float32),
        "n_samples": int(len(reliability))
    }


class SurrogateMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict_model(model, X, device="cpu"):
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        pred = model(x_tensor).cpu().numpy()
    return pred


def regression_metrics(y_true, y_pred):
    return {
        "pearson": float(pearsonr(y_true, y_pred)[0]),
        "spearman": float(spearmanr(y_true, y_pred)[0]),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def local_train_one_round(
    global_model,
    X_local,
    y_local,
    local_epochs=5,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-4,
    device="cpu"
):
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    criterion = nn.MSELoss()

    dataset = TensorDataset(
        torch.tensor(X_local, dtype=torch.float32),
        torch.tensor(y_local, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for _ in range(local_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = local_model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    return local_model.state_dict(), len(X_local)


def fedavg_state_dicts(state_dicts, weights):
    total_weight = float(sum(weights))
    avg_state = copy.deepcopy(state_dicts[0])

    for key in avg_state.keys():
        avg_state[key] = sum(
            state_dict[key] * (w / total_weight)
            for state_dict, w in zip(state_dicts, weights)
        )

    return avg_state


def evaluate_global_model(model, local_datasets, device="cpu"):
    X_all = np.vstack([d["X_sur"] for d in local_datasets]).astype(np.float32)
    y_all = np.concatenate([d["R_sur"] for d in local_datasets]).astype(np.float32)

    pred_all = predict_model(model, X_all, device=device)
    return regression_metrics(y_all, pred_all)


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "artifacts" / "models"
    output_dir = project_root / "artifacts" / "outputs"
    overhead_dir = project_root / "results" / "tables" / "overhead"

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_dir(overhead_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    clients, dataset_spec = load_experiment_clients(
        dataset=args.dataset,
        partition=args.partition,
        n_clients=args.n_clients,
        feature_column=args.feature_column,
        seed=args.seed,
        label_skew_alpha=args.label_skew_alpha,
    )
    scenario = dataset_spec.suffix
    output_suffix = scenario if args.seed == 42 else f"{scenario}_seed{args.seed}"

    tracker = OverheadTracker(experiment_name=f"with_surrogate_federated_training_{output_suffix}")

    local_datasets = [build_local_surrogate_dataset(c) for c in clients]

    print("\nLocal hash-based surrogate datasets")
    print("=" * 60)
    total_samples = 0
    for d in local_datasets:
        print(
            f"Client {d['client_id']} | {d['name']} | "
            f"X={d['X_sur'].shape} | R={d['R_sur'].shape}"
        )
        total_samples += d["n_samples"]

    print(f"Total surrogate samples: {total_samples}")

    input_dim = local_datasets[0]["X_sur"].shape[1]
    global_model = SurrogateMLP(input_dim=input_dim).to(device)
    global_model_bytes = get_model_nbytes(global_model)

    num_rounds = args.rounds
    local_epochs = args.local_epochs
    batch_size = 32
    lr = 1e-3
    weight_decay = 1e-4

    history = []

    print("\nStart federated surrogate training")
    print("=" * 60)

    total_start = time.perf_counter()

    for rnd in range(1, num_rounds + 1):
        round_start = time.perf_counter()

        local_states = []
        local_weights = []
        round_upload_bytes = 0
        round_download_bytes = 0
        round_local_train_time = 0.0

        for d in local_datasets:
            round_download_bytes += global_model_bytes

            local_start = time.perf_counter()
            state_dict, n_local = local_train_one_round(
                global_model=global_model,
                X_local=d["X_sur"],
                y_local=d["R_sur"],
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                device=device
            )
            local_elapsed = time.perf_counter() - local_start
            round_local_train_time += local_elapsed

            uploaded_bytes = get_state_dict_nbytes(state_dict)
            round_upload_bytes += uploaded_bytes

            local_states.append(state_dict)
            local_weights.append(n_local)

        agg_start = time.perf_counter()
        avg_state = fedavg_state_dicts(local_states, local_weights)
        global_model.load_state_dict(avg_state)
        agg_elapsed = time.perf_counter() - agg_start

        round_metrics = evaluate_global_model(
            global_model,
            local_datasets,
            device=device
        )
        round_metrics["round"] = rnd
        history.append(round_metrics)

        round_elapsed = time.perf_counter() - round_start

        tracker.log_round(
            round_idx=rnd,
            compute_time_sec=round_elapsed,
            upload_bytes=round_upload_bytes,
            download_bytes=round_download_bytes,
            extra={
                "num_clients": int(len(local_datasets)),
                "local_train_time_sec": float(round_local_train_time),
                "aggregation_time_sec": float(agg_elapsed),
                "model_size_mb": float(global_model_bytes / (1024.0 * 1024.0)),
                "pearson": float(round_metrics["pearson"]),
                "spearman": float(round_metrics["spearman"]),
                "rmse": float(round_metrics["rmse"]),
                "r2": float(round_metrics["r2"]),
            }
        )

        print(
            f"Round {rnd:02d} | "
            f"pearson={round_metrics['pearson']:.4f} | "
            f"spearman={round_metrics['spearman']:.4f} | "
            f"rmse={round_metrics['rmse']:.4f} | "
            f"r2={round_metrics['r2']:.4f} | "
            f"time={round_elapsed:.4f}s | "
            f"comm={(round_upload_bytes + round_download_bytes) / (1024.0 * 1024.0):.4f}MB"
        )

    total_elapsed = time.perf_counter() - total_start
    tracker.set_extra_info("n_clients", len(local_datasets))
    tracker.set_extra_info("n_samples", int(total_samples))
    tracker.set_extra_info("n_features", int(input_dim))
    tracker.set_extra_info("training_type", "fedavg")
    tracker.set_extra_info("dataset", dataset_spec.dataset)
    tracker.set_extra_info("partition", dataset_spec.partition)
    tracker.set_extra_info("feature_column", dataset_spec.feature_column or "")
    tracker.set_extra_info("label_skew_alpha", float(args.label_skew_alpha))
    tracker.set_extra_info("num_rounds", int(num_rounds))
    tracker.set_extra_info("local_epochs", int(local_epochs))
    tracker.set_extra_info("total_wall_time_sec", float(total_elapsed))

    model_path = model_dir / f"surrogate_model_mlp_fedavg_classaware_{output_suffix}.pt"
    history_path = output_dir / f"surrogate_metrics_mlp_fedavg_classaware_{output_suffix}.json"

    torch.save(
        {
            "model_state_dict": global_model.state_dict(),
            "input_dim": int(input_dim),
            "model_name": "SurrogateMLP",
            "target_type": "classaware_teacher_reliability",
            "training_type": "fedavg",
            "dataset": dataset_spec.dataset,
            "partition": dataset_spec.partition,
            "feature_column": dataset_spec.feature_column,
            "scenario": scenario,
            "seed": args.seed,
            "label_skew_alpha": args.label_skew_alpha,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs
        },
        model_path
    )

    final_metrics = evaluate_global_model(global_model, local_datasets, device=device)

    to_save = {
        "final_metrics": final_metrics,
        "history": history,
        "n_clients": len(local_datasets),
        "n_samples": int(total_samples),
        "n_features": int(input_dim),
        "training_type": "fedavg",
        "dataset": dataset_spec.dataset,
        "partition": dataset_spec.partition,
        "feature_column": dataset_spec.feature_column,
        "scenario": scenario,
        "seed": args.seed,
        "label_skew_alpha": args.label_skew_alpha,
        "num_rounds": num_rounds,
        "local_epochs": local_epochs
    }

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(to_save, f, indent=2)

    tracker.save_json(overhead_dir / f"surrogate_training_overhead_{output_suffix}.json")
    tracker.save_round_csv(overhead_dir / f"surrogate_training_rounds_{output_suffix}.csv")

    print("\nFinal federated surrogate metrics")
    for k, v in final_metrics.items():
        print(f"{k}: {v:.4f}")

    print(f"\nSaved model to: {model_path}")
    print(f"Saved metrics to: {history_path}")
    print(f"Saved overhead json to: {overhead_dir / f'surrogate_training_overhead_{output_suffix}.json'}")
