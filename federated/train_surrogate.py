# from pathlib import Path
# import json
# import joblib
# import pandas as pd
# import numpy as np
#
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.ensemble import HistGradientBoostingRegressor
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.neighbors import NearestNeighbors
# from scipy.stats import pearsonr, spearmanr
#
#
# feature_cols = [
#     'patientGender', 'patientAge', 'glasgowScale', 'hematocrit',
#     'hemoglobin', 'leucocitos', 'lymphocytes', 'urea',
#     'creatinine', 'platelets', 'diuresis', 'SBP', 'DBP',
#     'glasgowScale_missing'
# ]
#
# label_col = "outcomeType"
#
#
# def load_clients():
#     project_root = Path(__file__).resolve().parent.parent
#     data_dir = project_root / "data" / "federated"
#     files = sorted(data_dir.glob("*.csv"))
#
#     clients = []
#     for cid, f in enumerate(files):
#         df = pd.read_csv(f)
#         X = df[feature_cols].values
#         y = df[label_col].values
#
#         clients.append({
#             "client_id": cid,
#             "name": f.stem,
#             "X": X,
#             "y": y
#         })
#
#     return clients
#
#
# def train_and_split(X, y, test_size=0.2, random_state=42):
#     X_train, X_val, y_train, y_val = train_test_split(
#         X, y,
#         test_size=test_size,
#         stratify=y,
#         random_state=random_state
#     )
#
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_val_scaled = scaler.transform(X_val)
#
#     model = LogisticRegression(
#         max_iter=5000,
#         class_weight="balanced",
#         solver="lbfgs"
#     )
#     model.fit(X_train_scaled, y_train)
#
#     return model, scaler, X_train_scaled, X_val_scaled, y_train, y_val
#
#
# def compute_classaware_reliability(
#     X_train_scaled,
#     y_train,
#     X_val_scaled,
#     val_pred,
#     k=10
# ):
#     reliabilities = []
#
#     for i in range(len(X_val_scaled)):
#         x = X_val_scaled[i].reshape(1, -1)
#         pred_class = val_pred[i]
#
#         same_mask = (y_train == pred_class)
#         other_mask = (y_train != pred_class)
#
#         X_same = X_train_scaled[same_mask]
#         X_other = X_train_scaled[other_mask]
#
#         k_same = min(k, len(X_same))
#         k_other = min(k, len(X_other))
#
#         if k_same == 0 or k_other == 0:
#             reliabilities.append(0.5)
#             continue
#
#         nn_same = NearestNeighbors(n_neighbors=k_same)
#         nn_same.fit(X_same)
#         d_same, _ = nn_same.kneighbors(x)
#         d_same = d_same.mean()
#
#         nn_other = NearestNeighbors(n_neighbors=k_other)
#         nn_other.fit(X_other)
#         d_other, _ = nn_other.kneighbors(x)
#         d_other = d_other.mean()
#
#         score = d_other / (d_same + d_other + 1e-8)
#         reliabilities.append(score)
#
#     return np.array(reliabilities)
#
#
# def build_surrogate_dataset():
#     clients = load_clients()
#
#     X_all = []
#     R_all = []
#
#     print("Building class-aware surrogate dataset")
#     print("=" * 60)
#
#     for c in clients:
#         model, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
#             c["X"], c["y"]
#         )
#
#         val_pred = model.predict(X_val_scaled)
#
#         reliability = compute_classaware_reliability(
#             X_train_scaled=X_train_scaled,
#             y_train=y_train,
#             X_val_scaled=X_val_scaled,
#             val_pred=val_pred,
#             k=10
#         )
#
#         X_all.append(X_val_scaled)
#         R_all.append(reliability)
#
#         print(
#             f"Client {c['client_id']} | {c['name']} | "
#             f"added {len(reliability)} samples"
#         )
#
#     X_all = np.vstack(X_all)
#     R_all = np.concatenate(R_all)
#
#     return X_all, R_all
#
#
# def regression_metrics(y_true, y_pred):
#     pearson = pearsonr(y_true, y_pred)[0]
#     spearman = spearmanr(y_true, y_pred)[0]
#     mae = mean_absolute_error(y_true, y_pred)
#     rmse = mean_squared_error(y_true, y_pred) ** 0.5
#     r2 = r2_score(y_true, y_pred)
#
#     return {
#         "pearson": float(pearson),
#         "spearman": float(spearman),
#         "mae": float(mae),
#         "rmse": float(rmse),
#         "r2": float(r2),
#     }
#
#
# if __name__ == "__main__":
#     project_root = Path(__file__).resolve().parent.parent
#     model_dir = project_root / "artifacts" / "models"
#     output_dir = project_root / "artifacts" / "outputs"
#
#     model_dir.mkdir(parents=True, exist_ok=True)
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     X, R = build_surrogate_dataset()
#
#     print("\nSurrogate dataset built")
#     print("X shape:", X.shape)
#     print("R shape:", R.shape)
#     print("R min:", float(R.min()))
#     print("R max:", float(R.max()))
#
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, R,
#         test_size=0.2,
#         random_state=42
#     )
#
#     model = HistGradientBoostingRegressor(
#         max_depth=6,
#         learning_rate=0.05,
#         max_iter=300,
#         random_state=42
#     )
#
#     model.fit(X_train, y_train)
#
#     train_pred = model.predict(X_train)
#     test_pred = model.predict(X_test)
#
#     train_metrics = regression_metrics(y_train, train_pred)
#     test_metrics = regression_metrics(y_test, test_pred)
#
#     print("\nTrain metrics")
#     for k, v in train_metrics.items():
#         print(f"{k}: {v:.4f}")
#
#     print("\nTest metrics")
#     for k, v in test_metrics.items():
#         print(f"{k}: {v:.4f}")
#
#     model_path = model_dir / "surrogate_model_hgbr_classaware.joblib"
#     metrics_path = output_dir / "surrogate_metrics_hgbr_classaware.json"
#
#     joblib.dump(model, model_path)
#
#     metrics_to_save = {
#         "train_metrics": train_metrics,
#         "test_metrics": test_metrics,
#         "n_samples": int(len(R)),
#         "n_features": int(X.shape[1]),
#         "target_type": "classaware_teacher_reliability",
#         "model": "HistGradientBoostingRegressor"
#     }
#
#     with open(metrics_path, "w", encoding="utf-8") as f:
#         json.dump(metrics_to_save, f, indent=2)
#
#     print(f"\nSaved model to: {model_path}")
#     print(f"Saved metrics to: {metrics_path}")

from pathlib import Path
import json
import random
import sys
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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


feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit',
    'hemoglobin', 'leucocitos', 'lymphocytes', 'urea',
    'creatinine', 'platelets', 'diuresis', 'SBP', 'DBP',
    'glasgowScale_missing'
]

label_col = "outcomeType"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_clients():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "federated"
    files = sorted(data_dir.glob("*.csv"))

    clients = []
    for cid, f in enumerate(files):
        df = pd.read_csv(f)
        X = df[feature_cols].values.astype(np.float32)
        y = df[label_col].values.astype(np.int64)

        clients.append({
            "client_id": cid,
            "name": f.stem,
            "X": X,
            "y": y
        })

    return clients


def train_and_split(X, y, test_size=0.2, random_state=42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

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

    print("Building hash-based class-aware surrogate dataset")
    print("=" * 60)

    for c in clients:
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

        print(
            f"Client {c['client_id']} | {c['name']} | "
            f"added {len(reliability)} samples"
        )

    X_all = np.vstack(X_all).astype(np.float32)
    R_all = np.concatenate(R_all).astype(np.float32)

    return X_all, R_all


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


def regression_metrics(y_true, y_pred):
    pearson = pearsonr(y_true, y_pred)[0]
    spearman = spearmanr(y_true, y_pred)[0]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)

    return {
        "pearson": float(pearson),
        "spearman": float(spearman),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def predict_model(model, X, device):
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        preds = model(x_tensor).cpu().numpy()
    return preds


def train_mlp_surrogate(
    X_train,
    y_train,
    X_test,
    y_test,
    input_dim,
    epochs=200,
    batch_size=64,
    lr=1e-3,
    weight_decay=1e-4,
    device="cpu"
):
    model = SurrogateMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    criterion = nn.MSELoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    best_state = None
    best_val_rmse = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        train_pred = predict_model(model, X_train, device)
        test_pred = predict_model(model, X_test, device)

        val_rmse = mean_squared_error(y_test, test_pred) ** 0.5

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            train_r2 = r2_score(y_train, train_pred)
            test_r2 = r2_score(y_test, test_pred)
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={np.mean(epoch_losses):.6f} | "
                f"val_rmse={val_rmse:.6f} | "
                f"train_r2={train_r2:.4f} | test_r2={test_r2:.4f}"
            )

    model.load_state_dict(best_state)
    return model


if __name__ == "__main__":
    set_seed(42)

    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "artifacts" / "models"
    output_dir = project_root / "artifacts" / "outputs"

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    X, R = build_surrogate_dataset()

    print("\nSurrogate dataset built")
    print("X shape:", X.shape)
    print("R shape:", R.shape)
    print("R min:", float(R.min()))
    print("R max:", float(R.max()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, R,
        test_size=0.2,
        random_state=42
    )

    model = train_mlp_surrogate(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=X.shape[1],
        epochs=200,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        device=device
    )

    train_pred = predict_model(model, X_train, device)
    test_pred = predict_model(model, X_test, device)

    train_metrics = regression_metrics(y_train, train_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    print("\nTrain metrics")
    for k, v in train_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nTest metrics")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    model_path = model_dir / "surrogate_model_mlp_classaware.pt"
    metrics_path = output_dir / "surrogate_metrics_mlp_classaware.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": int(X.shape[1]),
            "model_name": "SurrogateMLP",
            "target_type": "classaware_teacher_reliability"
        },
        model_path
    )

    metrics_to_save = {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "n_samples": int(len(R)),
        "n_features": int(X.shape[1]),
        "target_type": "classaware_teacher_reliability",
        "model": "SurrogateMLP"
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)

    print(f"\nSaved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
