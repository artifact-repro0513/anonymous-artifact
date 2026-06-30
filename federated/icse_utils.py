from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.datasets import load_clients  # noqa: E402
from federated.reliability import compute_hash_classaware_reliability, postprocess_reliability  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]


@dataclass(frozen=True)
class Scenario:
    scenario: str
    dataset: str
    partition: str
    feature_column: str | None
    n_clients: int = 4


SCENARIOS = [
    Scenario("native", "native", "native", None),
    Scenario("chuc_iid", "chuc", "iid", None),
    Scenario("chuc_label_skew", "chuc", "label_skew", None),
    Scenario("chuc_feature_skew_killip_class", "chuc", "feature_skew", "killip_class"),
    Scenario("chuc_feature_skew_st_segment_elevation", "chuc", "feature_skew", "st_segment_elevation"),
    Scenario("support2_iid", "support2", "iid", None),
    Scenario("support2_label_skew", "support2", "label_skew", None),
    Scenario("support2_feature_skew_dzclass", "support2", "feature_skew", "dzclass"),
    Scenario("support2_feature_skew_ca", "support2", "feature_skew", "ca"),
]


class SurrogateMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scenario_output_suffix(scenario: str, seed: int) -> str:
    return scenario if seed == 42 else f"{scenario}_seed{seed}"


def ensure_dirs() -> tuple[Path, Path, Path]:
    output_dir = PROJECT_ROOT / "artifacts" / "outputs"
    table_dir = PROJECT_ROOT / "results" / "tables"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, table_dir, figure_dir


def selected_scenarios(dataset: str | None, partition: str | None, feature_column: str | None) -> list[Scenario]:
    scenarios = SCENARIOS
    if dataset is not None:
        scenarios = [s for s in scenarios if s.dataset == dataset]
    if partition is not None:
        scenarios = [s for s in scenarios if s.partition == partition]
    if feature_column is not None:
        scenarios = [s for s in scenarios if s.feature_column == feature_column]
    return scenarios


def load_scenario_clients(scenario: Scenario, seed: int) -> tuple[list[dict], str]:
    clients, spec = load_clients(
        dataset=scenario.dataset,
        partition=scenario.partition,
        n_clients=scenario.n_clients,
        feature_column=scenario.feature_column,
        seed=seed,
    )
    return clients, spec.suffix


def load_scenario_clients_with_alpha(
    scenario: Scenario,
    seed: int,
    label_skew_alpha: float,
) -> tuple[list[dict], str]:
    clients, spec = load_clients(
        dataset=scenario.dataset,
        partition=scenario.partition,
        n_clients=scenario.n_clients,
        feature_column=scenario.feature_column,
        seed=seed,
        label_skew_alpha=label_skew_alpha,
    )
    return clients, spec.suffix


def train_base_protocol(client: dict, seed: int) -> dict:
    X_base, X_eval, y_base, y_eval = train_test_split(
        client["X"],
        client["y"],
        test_size=0.2,
        stratify=client["y"],
        random_state=seed,
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_base_i = imputer.fit_transform(X_base)
    X_eval_i = imputer.transform(X_eval)
    X_base_scaled = scaler.fit_transform(X_base_i).astype(np.float32)
    X_eval_scaled = scaler.transform(X_eval_i).astype(np.float32)

    model = LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
    model.fit(X_base_scaled, y_base)
    probs = model.predict_proba(X_eval_scaled)
    preds = model.predict(X_eval_scaled)
    errors = (preds != y_eval).astype(np.int64)

    hash_teacher = compute_hash_classaware_reliability(
        X_train_scaled=X_base_scaled,
        y_train=y_base,
        X_query_scaled=X_eval_scaled,
        query_pred=preds,
        k=10,
        postprocess=True,
    ).astype(np.float32)
    original_teacher = compute_original_classaware_reliability(
        X_base_scaled,
        y_base,
        X_eval_scaled,
        preds,
        k=10,
        postprocess=True,
    ).astype(np.float32)

    idx = np.arange(len(X_eval_scaled))
    sur_train_idx, sur_eval_idx = train_test_split(
        idx,
        test_size=0.5,
        shuffle=True,
        random_state=seed,
    )
    return {
        "client_id": int(client["client_id"]),
        "client": client["name"],
        "X_base_raw": np.asarray(X_base, dtype=np.float32),
        "y_base": np.asarray(y_base, dtype=np.int64),
        "X_base_scaled": X_base_scaled,
        "X_eval_raw": np.asarray(X_eval, dtype=np.float32),
        "X_eval_scaled": X_eval_scaled,
        "y_eval": np.asarray(y_eval, dtype=np.int64),
        "preds": np.asarray(preds, dtype=np.int64),
        "probs": probs.astype(np.float32),
        "pmax": probs.max(axis=1).astype(np.float32),
        "entropy": predictive_entropy(probs).astype(np.float32),
        "margin": confidence_margin(probs).astype(np.float32),
        "errors": errors,
        "hash_teacher": hash_teacher,
        "original_teacher": original_teacher,
        "sur_train_idx": sur_train_idx.astype(np.int64),
        "sur_eval_idx": sur_eval_idx.astype(np.int64),
    }


def build_protocols(scenario: Scenario, seed: int) -> tuple[list[dict], str]:
    clients, suffix = load_scenario_clients(scenario, seed)
    return [train_base_protocol(client, seed) for client in clients], suffix


def protocol_eval_arrays(protocols: list[dict]) -> dict[str, np.ndarray]:
    arrays: dict[str, list[np.ndarray]] = {
        "errors": [],
        "pmax": [],
        "entropy": [],
        "margin": [],
        "hash_teacher": [],
        "original_teacher": [],
        "X_eval_scaled": [],
    }
    for p in protocols:
        idx = p["sur_eval_idx"]
        arrays["errors"].append(p["errors"][idx])
        arrays["pmax"].append(p["pmax"][idx])
        arrays["entropy"].append(p["entropy"][idx])
        arrays["margin"].append(p["margin"][idx])
        arrays["hash_teacher"].append(p["hash_teacher"][idx])
        arrays["original_teacher"].append(p["original_teacher"][idx])
        arrays["X_eval_scaled"].append(p["X_eval_scaled"][idx])
    return {k: np.concatenate(v) if k != "X_eval_scaled" else np.vstack(v) for k, v in arrays.items()}


def local_surrogate_datasets(protocols: list[dict]) -> list[dict]:
    rows = []
    for p in protocols:
        rows.append(
            {
                "client_id": p["client_id"],
                "client": p["client"],
                "X_train": p["X_eval_scaled"][p["sur_train_idx"]],
                "R_train": p["hash_teacher"][p["sur_train_idx"]],
                "X_eval": p["X_eval_scaled"][p["sur_eval_idx"]],
                "R_eval": p["hash_teacher"][p["sur_eval_idx"]],
                "errors_eval": p["errors"][p["sur_eval_idx"]],
            }
        )
    return rows


def compute_original_classaware_reliability(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_query_scaled: np.ndarray,
    query_pred: np.ndarray,
    k: int = 10,
    postprocess: bool = True,
) -> np.ndarray:
    scores = []
    for x, pred_class in zip(X_query_scaled, query_pred):
        same = X_train_scaled[y_train == pred_class]
        other = X_train_scaled[y_train != pred_class]
        k_same = min(k, len(same))
        k_other = min(k, len(other))
        if k_same == 0 or k_other == 0:
            scores.append(0.5)
            continue
        d_same = nearest_mean_distance(same, x, k_same)
        d_other = nearest_mean_distance(other, x, k_other)
        scores.append(d_other / (d_same + d_other + 1e-8))
    scores_arr = np.asarray(scores, dtype=np.float32)
    return postprocess_reliability(scores_arr) if postprocess else scores_arr


def nearest_mean_distance(X_ref: np.ndarray, x: np.ndarray, k: int) -> float:
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_ref)
    return float(nn.kneighbors(x.reshape(1, -1), return_distance=True)[0].mean())


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    return -np.sum(probs * np.log(probs + 1e-12), axis=1)


def confidence_margin(probs: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def risk_at_k(errors: np.ndarray, reliability: np.ndarray, k: float = 0.05) -> float:
    n_select = max(1, int(np.ceil(len(errors) * k)))
    idx = np.argsort(reliability)[:n_select]
    return float(errors[idx].mean())


def detection_metrics(errors: np.ndarray, reliability: np.ndarray, higher_is_more_reliable: bool = True) -> dict[str, float]:
    error_scores = -reliability if higher_is_more_reliable else reliability
    return {
        "auroc": float(roc_auc_score(errors, error_scores)),
        "auprc": float(average_precision_score(errors, error_scores)),
        "risk_at_5": risk_at_k(errors, reliability if higher_is_more_reliable else -reliability, 0.05),
    }


def regression_metrics(reference: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if np.std(reference) == 0 or np.std(scores) == 0:
        pearson = np.nan
        spearman = np.nan
    else:
        pearson = pearsonr(reference, scores)[0]
        spearman = spearmanr(reference, scores)[0]
    return {
        "r2": float(r2_score(reference, scores)),
        "pearson": float(pearson),
        "spearman": float(spearman),
    }


def load_federated_surrogate(scenario: str, seed: int, device: str = "cpu") -> SurrogateMLP:
    suffix = scenario_output_suffix(scenario, seed)
    path = PROJECT_ROOT / "artifacts" / "models" / f"surrogate_model_mlp_fedavg_classaware_{suffix}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing federated surrogate checkpoint: {path}")
    checkpoint = torch.load(path, map_location=device)
    model = SurrogateMLP(input_dim=int(checkpoint["input_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_surrogate(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float32)


def train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    input_dim: int,
    seed: int,
    epochs: int = 120,
    batch_size: int = 32,
    device: str = "cpu",
) -> SurrogateMLP:
    set_seed(seed)
    model = SurrogateMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


def summarize_metric_table(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    grouped = df.groupby(group_cols, dropna=False, sort=False)
    rows = []
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            row[f"mean_{col}"] = float(group[col].mean())
            row[f"std_{col}"] = float(group[col].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
