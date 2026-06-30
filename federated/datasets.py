from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parent.parent

NATIVE_FEATURE_COLS = [
    "patientGender",
    "patientAge",
    "glasgowScale",
    "hematocrit",
    "hemoglobin",
    "leucocitos",
    "lymphocytes",
    "urea",
    "creatinine",
    "platelets",
    "diuresis",
    "SBP",
    "DBP",
    "glasgowScale_missing",
]
NATIVE_LABEL_COL = "outcomeType"

CHUC_FEATURE_COLS = [
    "age",
    "systolic_bp",
    "heart_rate",
    "killip_class",
    "glomerular_filtration_ratio",
    "albumin",
    "pcr",
    "max_troponin",
    "max_creatinine",
    "st_segment_elevation",
]
CHUC_LABEL_COL = "death_6_months"

SUPPORT2_FEATURE_COLS = [
    "age",
    "sex",
    "dzgroup",
    "dzclass",
    "num.co",
    "diabetes",
    "dementia",
    "ca",
    "meanbp",
    "wblc",
    "hrt",
    "resp",
    "temp",
    "pafi",
    "alb",
    "bili",
    "crea",
    "sod",
    "ph",
    "glucose",
    "bun",
    "urine",
]
SUPPORT2_CATEGORICAL_COLS = ["sex", "dzgroup", "dzclass", "ca"]
SUPPORT2_LABEL_COL = "hospdead"

DatasetName = Literal["native", "chuc", "support2"]
PartitionName = Literal["native", "iid", "label_skew", "feature_skew"]


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    partition: str
    feature_column: str | None
    n_clients: int
    suffix: str


def scenario_suffix(dataset: str, partition: str = "native", feature_column: str | None = None) -> str:
    if dataset == "native":
        return "native"
    parts = [dataset, partition]
    if feature_column:
        parts.append(feature_column)
    return "_".join(str(part).replace("-", "_") for part in parts)


def load_clients(
    dataset: DatasetName = "native",
    partition: PartitionName = "native",
    n_clients: int = 4,
    feature_column: str | None = None,
    seed: int = 42,
    label_skew_alpha: float = 0.4,
) -> tuple[list[dict], DatasetSpec]:
    if dataset == "native":
        clients = load_native_clients()
        spec = DatasetSpec(
            dataset="native",
            partition="native",
            feature_column=None,
            n_clients=len(clients),
            suffix=scenario_suffix("native"),
        )
        return clients, spec

    if partition == "native":
        partition = "iid"

    if dataset == "chuc":
        clients = load_chuc_clients(
            partition=partition,
            n_clients=n_clients,
            feature_column=feature_column,
            seed=seed,
            label_skew_alpha=label_skew_alpha,
        )
    elif dataset == "support2":
        clients = load_support2_clients(
            partition=partition,
            n_clients=n_clients,
            feature_column=feature_column,
            seed=seed,
            label_skew_alpha=label_skew_alpha,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    spec = DatasetSpec(
        dataset=dataset,
        partition=partition,
        feature_column=feature_column,
        n_clients=n_clients,
        suffix=scenario_suffix(dataset, partition, feature_column),
    )
    return clients, spec


def load_native_clients() -> list[dict]:
    data_dir = PROJECT_ROOT / "data" / "federated"
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"No native client CSV files found in {data_dir}")

    clients = []
    for cid, path in enumerate(files):
        df = pd.read_csv(path)
        missing = [c for c in NATIVE_FEATURE_COLS + [NATIVE_LABEL_COL] if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        X = df[NATIVE_FEATURE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        y = pd.to_numeric(df[NATIVE_LABEL_COL], errors="coerce").fillna(0).astype(int).to_numpy()
        clients.append({"client_id": cid, "name": path.stem, "X": X, "y": y.astype(np.int64)})
    return clients


def load_chuc_clients(
    partition: PartitionName,
    n_clients: int,
    feature_column: str | None,
    seed: int,
    label_skew_alpha: float = 0.4,
) -> list[dict]:
    path = PROJECT_ROOT / "data" / "chuc" / "CHUC.txt"
    df = load_chuc_txt(path)
    if partition == "feature_skew" and feature_column is None:
        feature_column = "killip_class"
    indices = make_client_indices(
        df=df,
        n_clients=n_clients,
        partition=partition,
        label_col=CHUC_LABEL_COL,
        feature_column=feature_column,
        seed=seed,
        label_skew_alpha=label_skew_alpha,
    )
    return dataframe_to_clients(
        df=df,
        indices=indices,
        feature_cols=CHUC_FEATURE_COLS,
        label_col=CHUC_LABEL_COL,
        client_prefix=f"chuc_{partition}",
    )


def load_support2_clients(
    partition: PartitionName,
    n_clients: int,
    feature_column: str | None,
    seed: int,
    label_skew_alpha: float = 0.4,
) -> list[dict]:
    path = PROJECT_ROOT / "data" / "support2" / "support2.csv"
    df = load_support2_csv(path)
    if partition == "feature_skew" and feature_column is None:
        feature_column = "dzclass"
    indices = make_client_indices(
        df=df,
        n_clients=n_clients,
        partition=partition,
        label_col=SUPPORT2_LABEL_COL,
        feature_column=feature_column,
        seed=seed,
        label_skew_alpha=label_skew_alpha,
    )
    x_df = encode_support2_features(df)
    x_all = x_df.to_numpy(np.float32)
    y = df[SUPPORT2_LABEL_COL].to_numpy(dtype=np.int64)

    clients = []
    for cid, idx in enumerate(indices):
        idx = np.asarray(idx, dtype=int)
        clients.append(
            {
                "client_id": cid,
                "name": f"support2_{partition}_{cid}",
                "X": x_all[idx],
                "y": y[idx],
            }
        )
    return clients


def load_chuc_txt(path: Path) -> pd.DataFrame:
    data = np.loadtxt(path)
    data = np.atleast_2d(data)
    expected_cols = len(CHUC_FEATURE_COLS) + 1
    if data.ndim != 2 or data.shape[1] != expected_cols:
        raise ValueError(f"Expected CHUC matrix with {expected_cols} columns, got {data.shape}")
    df = pd.DataFrame(data, columns=CHUC_FEATURE_COLS + [CHUC_LABEL_COL])
    df[CHUC_LABEL_COL] = df[CHUC_LABEL_COL].astype(int)
    df["st_segment_elevation"] = df["st_segment_elevation"].astype(int)
    return df


def load_support2_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in SUPPORT2_FEATURE_COLS + [SUPPORT2_LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing SUPPORT2 columns: {missing}")
    df = df.copy()
    df[SUPPORT2_LABEL_COL] = (
        pd.to_numeric(df[SUPPORT2_LABEL_COL], errors="coerce").fillna(0).astype(int)
    )
    return df


def encode_support2_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[SUPPORT2_FEATURE_COLS].copy()
    for col in x.columns:
        if col not in SUPPORT2_CATEGORICAL_COLS:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    return pd.get_dummies(x, columns=SUPPORT2_CATEGORICAL_COLS, dummy_na=True, dtype=float)


def dataframe_to_clients(
    df: pd.DataFrame,
    indices: list[np.ndarray],
    feature_cols: list[str],
    label_col: str,
    client_prefix: str,
) -> list[dict]:
    x_all = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    y_all = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int).to_numpy(np.int64)
    clients = []
    for cid, idx in enumerate(indices):
        idx = np.asarray(idx, dtype=int)
        clients.append(
            {
                "client_id": cid,
                "name": f"{client_prefix}_{cid}",
                "X": x_all[idx],
                "y": y_all[idx],
            }
        )
    return clients


def make_client_indices(
    df: pd.DataFrame,
    n_clients: int,
    partition: PartitionName,
    label_col: str,
    feature_column: str | None,
    seed: int,
    label_skew_alpha: float = 0.4,
) -> list[np.ndarray]:
    if n_clients < 2:
        raise ValueError("n_clients must be at least 2")
    if partition == "iid":
        return iid_indices(df[label_col].to_numpy(), n_clients, seed)
    if partition == "label_skew":
        return label_skew_indices(df[label_col].to_numpy(), n_clients, seed, alpha=label_skew_alpha)
    if partition == "feature_skew":
        if not feature_column:
            raise ValueError("feature_column is required for feature_skew")
        if feature_column not in df.columns:
            raise ValueError(f"feature skew column {feature_column!r} is not present")
        return feature_skew_indices(df[feature_column].to_numpy(), n_clients)
    raise ValueError(f"Unknown partition: {partition}")


def iid_indices(y: np.ndarray, n_clients: int, seed: int) -> list[np.ndarray]:
    splitter = StratifiedKFold(n_splits=n_clients, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(y))
    return [test_idx for _, test_idx in splitter.split(dummy_x, y)]


def label_skew_indices(
    y: np.ndarray,
    n_clients: int,
    seed: int,
    alpha: float = 0.4,
) -> list[np.ndarray]:
    # Dirichlet label skew is a standard synthetic non-IID FL split.
    if alpha <= 0:
        raise ValueError("label-skew alpha must be positive")
    rng = np.random.default_rng(seed)
    client_indices = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        label_idx = np.flatnonzero(y == label)
        rng.shuffle(label_idx)
        min_per_client = 2
        if len(label_idx) < n_clients * min_per_client:
            raise ValueError(
                f"Not enough samples for label {label} to build a safe label-skew split"
            )
        for cid in range(n_clients):
            start = cid * min_per_client
            end = start + min_per_client
            client_indices[cid].extend(label_idx[start:end].tolist())
        label_idx = label_idx[n_clients * min_per_client :]
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        split_points = (np.cumsum(proportions)[:-1] * len(label_idx)).astype(int)
        for cid, chunk in enumerate(np.split(label_idx, split_points)):
            client_indices[cid].extend(chunk.tolist())

    result = []
    for indices in client_indices:
        arr = np.asarray(indices, dtype=int)
        rng.shuffle(arr)
        result.append(arr)
    return result


def feature_skew_indices(values: np.ndarray, n_clients: int) -> list[np.ndarray]:
    order = np.argsort(values, kind="mergesort")
    return [chunk.astype(int) for chunk in np.array_split(order, n_clients)]
