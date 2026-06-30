import os
import json
from typing import Dict, List

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Project paths
# =========================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

FEDERATED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "federated")
RESULT_TABLE_DIR = os.path.join(PROJECT_ROOT, "results", "tables", "overhead")
RESULT_FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures", "overhead")
os.makedirs(RESULT_TABLE_DIR, exist_ok=True)
os.makedirs(RESULT_FIG_DIR, exist_ok=True)

# =========================
# Config
# =========================
M_HASH = 128
HIDDEN1 = 64
HIDDEN2 = 32

FLOAT_SIZE_BYTES = 4   # float32
INT_SIZE_BYTES = 4     # int32

# surrogate training estimation
LOCAL_EPOCHS = 3
# forward + backward rough factor
SURROGATE_TRAIN_FACTOR = 2

LABEL_CANDIDATES = [
    "label", "target", "outcome", "death", "y", "outcomeType"
]


# =========================
# Utility
# =========================
def find_client_csvs(data_dir: str) -> List[str]:
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Federated data dir not found: {data_dir}")

    files = []
    for fn in os.listdir(data_dir):
        if fn.lower().endswith(".csv"):
            files.append(os.path.join(data_dir, fn))

    files.sort()
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    return files


def detect_label_column(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[-1]


def get_client_stats(csv_path: str) -> Dict:
    df = pd.read_csv(csv_path)
    label_col = detect_label_column(df)
    feature_cols = [c for c in df.columns if c != label_col]

    return {
        "file": os.path.basename(csv_path),
        "client_name": os.path.splitext(os.path.basename(csv_path))[0],
        "n_samples": len(df),
        "d_features": len(feature_cols),
        "label_col": label_col,
    }


def mlp_param_count(input_dim: int, h1: int, h2: int, out_dim: int = 1) -> int:
    return (
        input_dim * h1 + h1 +
        h1 * h2 + h2 +
        h2 * out_dim + out_dim
    )


def bytes_to_mb(x: float) -> float:
    return x / (1024 * 1024)


def weighted_average(values: List[float], weights: List[float]) -> float:
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_weight


# =========================
# Overhead estimation
# =========================
def estimate_without_surrogate_deployment(
    client_stats: List[Dict],
    m_hash: int
) -> Dict:
    """
    Direct hash-based reliability estimation at deployment:
    1) hash projection: O(m * d)
    2) local hash-code matching: O(n_k * m)

    Also estimates local storage for keeping hash representations.
    """
    per_client = []

    for s in client_stats:
        n = s["n_samples"]
        d = s["d_features"]

        deploy_hash_ops = m_hash * d
        deploy_neighbor_ops = n * m_hash
        deploy_total_ops = deploy_hash_ops + deploy_neighbor_ops

        # store one int32 hash value per hash function per local sample
        direct_storage_bytes = n * m_hash * INT_SIZE_BYTES

        per_client.append({
            "client_name": s["client_name"],
            "file": s["file"],
            "n_samples": n,
            "d_features": d,
            "deploy_hash_ops_per_sample": deploy_hash_ops,
            "deploy_neighbor_ops_per_sample": deploy_neighbor_ops,
            "deploy_total_ops_per_sample": deploy_total_ops,
            "direct_storage_mb": bytes_to_mb(direct_storage_bytes),
        })

    return {
        "scheme": "without_surrogate",
        "stage": "deployment",
        "per_client": per_client,
    }


def estimate_with_surrogate_training(
    client_stats: List[Dict],
    m_hash: int,
    h1: int,
    h2: int,
    local_epochs: int,
    train_factor: int
) -> Dict:
    """
    Surrogate-based reliability estimation training overhead:
    1) local hash construction: O(n_k * m * d)
    2) local neighborhood search: O(n_k^2 * m)
    3) surrogate training: rough estimate based on parameter count and samples
    4) model upload/download communication
    """
    per_client = []

    total_upload_bytes = 0
    total_download_bytes = 0

    for s in client_stats:
        n = s["n_samples"]
        d = s["d_features"]

        train_hash_build_ops = n * m_hash * d
        train_neighbor_ops = (n ** 2) * m_hash

        n_params = mlp_param_count(d, h1, h2, out_dim=1)

        # rough estimate: forward + backward over all samples for multiple local epochs
        surrogate_train_ops = local_epochs * n * n_params * train_factor

        upload_bytes = n_params * FLOAT_SIZE_BYTES
        download_bytes = n_params * FLOAT_SIZE_BYTES
        model_storage_bytes = n_params * FLOAT_SIZE_BYTES

        total_upload_bytes += upload_bytes
        total_download_bytes += download_bytes

        per_client.append({
            "client_name": s["client_name"],
            "file": s["file"],
            "n_samples": n,
            "d_features": d,
            "train_hash_build_ops": train_hash_build_ops,
            "train_neighbor_ops": train_neighbor_ops,
            "surrogate_train_ops": surrogate_train_ops,
            "train_total_ops": train_hash_build_ops + train_neighbor_ops + surrogate_train_ops,
            "surrogate_params": n_params,
            "upload_mb": bytes_to_mb(upload_bytes),
            "download_mb": bytes_to_mb(download_bytes),
            "total_comm_mb": bytes_to_mb(upload_bytes + download_bytes),
            "surrogate_model_storage_mb": bytes_to_mb(model_storage_bytes),
        })

    return {
        "scheme": "with_surrogate",
        "stage": "training",
        "per_client": per_client,
        "total_upload_mb": bytes_to_mb(total_upload_bytes),
        "total_download_mb": bytes_to_mb(total_download_bytes),
        "total_comm_mb": bytes_to_mb(total_upload_bytes + total_download_bytes),
    }


def estimate_with_surrogate_deployment(
    client_stats: List[Dict],
    h1: int,
    h2: int
) -> Dict:
    """
    Surrogate-based deployment overhead:
    only one MLP forward pass per new sample.
    """
    per_client = []

    for s in client_stats:
        d = s["d_features"]
        n_params = mlp_param_count(d, h1, h2, out_dim=1)
        deploy_forward_ops = n_params

        per_client.append({
            "client_name": s["client_name"],
            "file": s["file"],
            "n_samples": s["n_samples"],
            "d_features": d,
            "surrogate_params": n_params,
            "deploy_forward_ops_per_sample": deploy_forward_ops,
            "surrogate_storage_mb": bytes_to_mb(n_params * FLOAT_SIZE_BYTES),
        })

    return {
        "scheme": "with_surrogate",
        "stage": "deployment",
        "per_client": per_client,
    }


# =========================
# Build dataframes
# =========================
def build_per_client_comparison_df(
    without_dep: Dict,
    with_train: Dict,
    with_dep: Dict
) -> pd.DataFrame:
    direct_map = {x["client_name"]: x for x in without_dep["per_client"]}
    train_map = {x["client_name"]: x for x in with_train["per_client"]}
    sur_dep_map = {x["client_name"]: x for x in with_dep["per_client"]}

    rows = []
    client_names = list(direct_map.keys())

    for client_name in client_names:
        d0 = direct_map[client_name]
        t1 = train_map[client_name]
        d1 = sur_dep_map[client_name]

        direct_deploy = d0["deploy_total_ops_per_sample"]
        sur_deploy = d1["deploy_forward_ops_per_sample"]

        reduction_percent = 0.0
        speedup_x = 0.0
        if direct_deploy > 0:
            reduction_percent = (direct_deploy - sur_deploy) / direct_deploy * 100.0
            speedup_x = direct_deploy / sur_deploy if sur_deploy > 0 else 0.0

        rows.append({
            "client_name": client_name,
            "n_samples": d0["n_samples"],
            "d_features": d0["d_features"],

            "direct_deploy_hash_ops_per_sample": d0["deploy_hash_ops_per_sample"],
            "direct_deploy_neighbor_ops_per_sample": d0["deploy_neighbor_ops_per_sample"],
            "direct_deploy_total_ops_per_sample": direct_deploy,

            "surrogate_train_hash_build_ops": t1["train_hash_build_ops"],
            "surrogate_train_neighbor_ops": t1["train_neighbor_ops"],
            "surrogate_train_model_ops": t1["surrogate_train_ops"],
            "surrogate_train_total_ops": t1["train_total_ops"],

            "surrogate_deploy_forward_ops_per_sample": sur_deploy,

            "upload_mb": t1["upload_mb"],
            "download_mb": t1["download_mb"],
            "total_comm_mb": t1["total_comm_mb"],

            "direct_storage_mb": d0["direct_storage_mb"],
            "surrogate_storage_mb": d1["surrogate_storage_mb"],

            "deploy_reduction_percent": reduction_percent,
            "deploy_speedup_x": speedup_x,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by="n_samples", ascending=False).reset_index(drop=True)
    return df


def build_training_breakdown_df(with_train: Dict) -> pd.DataFrame:
    rows = []
    for x in with_train["per_client"]:
        rows.append({
            "client_name": x["client_name"],
            "n_samples": x["n_samples"],
            "d_features": x["d_features"],
            "hash_build_ops": x["train_hash_build_ops"],
            "neighbor_search_ops": x["train_neighbor_ops"],
            "surrogate_train_ops": x["surrogate_train_ops"],
            "total_train_ops": x["train_total_ops"],
            "upload_mb": x["upload_mb"],
            "download_mb": x["download_mb"],
            "total_comm_mb": x["total_comm_mb"],
        })

    df = pd.DataFrame(rows).sort_values(by="n_samples", ascending=False).reset_index(drop=True)
    return df


def build_summary_df(per_client_df: pd.DataFrame) -> pd.DataFrame:
    weights = per_client_df["n_samples"].tolist()

    macro_direct_deploy_hash = per_client_df["direct_deploy_hash_ops_per_sample"].mean()
    macro_direct_deploy_neighbor = per_client_df["direct_deploy_neighbor_ops_per_sample"].mean()
    macro_direct_deploy_total = per_client_df["direct_deploy_total_ops_per_sample"].mean()
    macro_sur_deploy_forward = per_client_df["surrogate_deploy_forward_ops_per_sample"].mean()
    macro_reduction = per_client_df["deploy_reduction_percent"].mean()
    macro_speedup = per_client_df["deploy_speedup_x"].mean()

    weighted_direct_deploy_hash = weighted_average(
        per_client_df["direct_deploy_hash_ops_per_sample"].tolist(), weights
    )
    weighted_direct_deploy_neighbor = weighted_average(
        per_client_df["direct_deploy_neighbor_ops_per_sample"].tolist(), weights
    )
    weighted_direct_deploy_total = weighted_average(
        per_client_df["direct_deploy_total_ops_per_sample"].tolist(), weights
    )
    weighted_sur_deploy_forward = weighted_average(
        per_client_df["surrogate_deploy_forward_ops_per_sample"].tolist(), weights
    )
    weighted_reduction = (
        (weighted_direct_deploy_total - weighted_sur_deploy_forward) /
        weighted_direct_deploy_total * 100.0
        if weighted_direct_deploy_total > 0 else 0.0
    )
    weighted_speedup = (
        weighted_direct_deploy_total / weighted_sur_deploy_forward
        if weighted_sur_deploy_forward > 0 else 0.0
    )

    total_hash_build_ops = per_client_df["surrogate_train_hash_build_ops"].sum()
    total_neighbor_ops = per_client_df["surrogate_train_neighbor_ops"].sum()
    total_model_train_ops = per_client_df["surrogate_train_model_ops"].sum()
    total_train_ops = per_client_df["surrogate_train_total_ops"].sum()

    total_upload_mb = per_client_df["upload_mb"].sum()
    total_download_mb = per_client_df["download_mb"].sum()
    total_comm_mb = per_client_df["total_comm_mb"].sum()

    total_direct_storage_mb = per_client_df["direct_storage_mb"].sum()
    total_surrogate_storage_mb = per_client_df["surrogate_storage_mb"].sum()

    rows = [
        {
            "scheme": "without_surrogate",
            "averaging": "macro",
            "train_hash_build_ops": 0,
            "train_neighbor_ops": 0,
            "train_surrogate_model_ops": 0,
            "training_total_ops": 0,
            "deploy_hash_ops_per_sample": macro_direct_deploy_hash,
            "deploy_neighbor_ops_per_sample": macro_direct_deploy_neighbor,
            "deploy_forward_ops_per_sample": 0,
            "deployment_total_ops_per_sample": macro_direct_deploy_total,
            "upload_mb": 0.0,
            "download_mb": 0.0,
            "training_total_comm_mb": 0.0,
            "storage_mb": total_direct_storage_mb,
            "deployment_reduction_percent": None,
            "deployment_speedup_x": None,
        },
        {
            "scheme": "with_surrogate",
            "averaging": "macro",
            "train_hash_build_ops": total_hash_build_ops,
            "train_neighbor_ops": total_neighbor_ops,
            "train_surrogate_model_ops": total_model_train_ops,
            "training_total_ops": total_train_ops,
            "deploy_hash_ops_per_sample": 0,
            "deploy_neighbor_ops_per_sample": 0,
            "deploy_forward_ops_per_sample": macro_sur_deploy_forward,
            "deployment_total_ops_per_sample": macro_sur_deploy_forward,
            "upload_mb": total_upload_mb,
            "download_mb": total_download_mb,
            "training_total_comm_mb": total_comm_mb,
            "storage_mb": total_surrogate_storage_mb,
            "deployment_reduction_percent": macro_reduction,
            "deployment_speedup_x": macro_speedup,
        },
        {
            "scheme": "without_surrogate",
            "averaging": "weighted",
            "train_hash_build_ops": 0,
            "train_neighbor_ops": 0,
            "train_surrogate_model_ops": 0,
            "training_total_ops": 0,
            "deploy_hash_ops_per_sample": weighted_direct_deploy_hash,
            "deploy_neighbor_ops_per_sample": weighted_direct_deploy_neighbor,
            "deploy_forward_ops_per_sample": 0,
            "deployment_total_ops_per_sample": weighted_direct_deploy_total,
            "upload_mb": 0.0,
            "download_mb": 0.0,
            "training_total_comm_mb": 0.0,
            "storage_mb": total_direct_storage_mb,
            "deployment_reduction_percent": None,
            "deployment_speedup_x": None,
        },
        {
            "scheme": "with_surrogate",
            "averaging": "weighted",
            "train_hash_build_ops": total_hash_build_ops,
            "train_neighbor_ops": total_neighbor_ops,
            "train_surrogate_model_ops": total_model_train_ops,
            "training_total_ops": total_train_ops,
            "deploy_hash_ops_per_sample": 0,
            "deploy_neighbor_ops_per_sample": 0,
            "deploy_forward_ops_per_sample": weighted_sur_deploy_forward,
            "deployment_total_ops_per_sample": weighted_sur_deploy_forward,
            "upload_mb": total_upload_mb,
            "download_mb": total_download_mb,
            "training_total_comm_mb": total_comm_mb,
            "storage_mb": total_surrogate_storage_mb,
            "deployment_reduction_percent": weighted_reduction,
            "deployment_speedup_x": weighted_speedup,
        },
    ]

    return pd.DataFrame(rows)


# =========================
# Export helpers
# =========================
def export_latex_table(summary_df: pd.DataFrame, latex_path: str) -> None:
    """
    Exports a compact LaTeX table using the weighted rows.
    """
    direct_row = summary_df[
        (summary_df["scheme"] == "without_surrogate") &
        (summary_df["averaging"] == "weighted")
    ].iloc[0]

    sur_row = summary_df[
        (summary_df["scheme"] == "with_surrogate") &
        (summary_df["averaging"] == "weighted")
    ].iloc[0]

    latex = rf"""
\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{5pt}}
\caption{{Detailed overhead comparison between direct hash-based and surrogate-based reliability estimation.}}
\label{{tab:overhead_comparison}}
\begin{{tabular}}{{lcccccc}}
\toprule
Scheme &
\makecell{{Training\\Computation\\(estimated operations)}} &
\makecell{{Deployment\\Computation / Sample\\(estimated operations)}} &
\makecell{{Upload\\(MB)}} &
\makecell{{Download\\(MB)}} &
\makecell{{Training Total\\Communication (MB)}} &
\makecell{{Deployment\\Reduction}} \\
\midrule
Direct hash-based &
0 &
{int(round(direct_row["deployment_total_ops_per_sample"])):,} &
0 &
0 &
0 &
-- \\
Surrogate-based &
{direct_scientific_notation(sur_row["training_total_ops"])} &
{int(round(sur_row["deployment_total_ops_per_sample"])):,} &
{sur_row["upload_mb"]:.4f} &
{sur_row["download_mb"]:.4f} &
{sur_row["training_total_comm_mb"]:.4f} &
{sur_row["deployment_reduction_percent"]:.2f}\% \\
\bottomrule
\end{{tabular}}
\end{{table*}}
""".strip()

    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex)


def direct_scientific_notation(x: float) -> str:
    if x == 0:
        return "0"
    exp = 0
    base = float(x)
    while abs(base) >= 10:
        base /= 10.0
        exp += 1
    return rf"${base:.2f} \times 10^{exp}$"


def plot_deployment_overhead(per_client_df: pd.DataFrame, fig_path: str) -> None:
    df = per_client_df.copy()
    df = df.sort_values(by="n_samples", ascending=False)

    x = list(range(len(df)))
    width = 0.38

    plt.figure(figsize=(10, 5))
    plt.bar(
        [i - width / 2 for i in x],
        df["direct_deploy_total_ops_per_sample"],
        width=width,
        label="Direct hash-based"
    )
    plt.bar(
        [i + width / 2 for i in x],
        df["surrogate_deploy_forward_ops_per_sample"],
        width=width,
        label="Surrogate-based"
    )
    plt.xticks(x, df["client_name"], rotation=30, ha="right")
    plt.ylabel("Estimated operations per sample")
    plt.xlabel("Client")
    plt.title("Deployment overhead by client")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# Main
# =========================
def main():
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("FEDERATED_DATA_DIR =", FEDERATED_DATA_DIR)
    print("RESULT_TABLE_DIR =", RESULT_TABLE_DIR)
    print("RESULT_FIG_DIR =", RESULT_FIG_DIR)

    csv_files = find_client_csvs(FEDERATED_DATA_DIR)
    client_stats = [get_client_stats(p) for p in csv_files]

    print("\n===== Client Stats =====")
    for s in client_stats:
        print(s)

    without_dep = estimate_without_surrogate_deployment(
        client_stats=client_stats,
        m_hash=M_HASH
    )

    with_train = estimate_with_surrogate_training(
        client_stats=client_stats,
        m_hash=M_HASH,
        h1=HIDDEN1,
        h2=HIDDEN2,
        local_epochs=LOCAL_EPOCHS,
        train_factor=SURROGATE_TRAIN_FACTOR
    )

    with_dep = estimate_with_surrogate_deployment(
        client_stats=client_stats,
        h1=HIDDEN1,
        h2=HIDDEN2
    )

    per_client_df = build_per_client_comparison_df(
        without_dep=without_dep,
        with_train=with_train,
        with_dep=with_dep
    )

    summary_df = build_summary_df(per_client_df)
    training_breakdown_df = build_training_breakdown_df(with_train)

    detail_path = os.path.join(RESULT_TABLE_DIR, "overhead_detail.json")
    per_client_path = os.path.join(RESULT_TABLE_DIR, "overhead_per_client.csv")
    summary_path = os.path.join(RESULT_TABLE_DIR, "overhead_summary.csv")
    training_breakdown_path = os.path.join(RESULT_TABLE_DIR, "overhead_training_breakdown.csv")
    latex_path = os.path.join(RESULT_TABLE_DIR, "overhead_table.tex")
    fig_path = os.path.join(RESULT_FIG_DIR, "deployment_overhead_by_client.png")

    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump({
            "without_surrogate_deployment": without_dep,
            "with_surrogate_training": with_train,
            "with_surrogate_deployment": with_dep,
        }, f, indent=2, ensure_ascii=False)

    per_client_df.to_csv(per_client_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    training_breakdown_df.to_csv(training_breakdown_path, index=False, encoding="utf-8-sig")

    export_latex_table(summary_df, latex_path)
    plot_deployment_overhead(per_client_df, fig_path)

    print("\n===== Per-Client Overhead =====")
    print(per_client_df)

    print("\n===== Overhead Summary =====")
    print(summary_df)

    print("\n===== Training Breakdown =====")
    print(training_breakdown_df)

    print(f"\nSaved detail to: {detail_path}")
    print(f"Saved per-client table to: {per_client_path}")
    print(f"Saved summary to: {summary_path}")
    print(f"Saved training breakdown to: {training_breakdown_path}")
    print(f"Saved LaTeX table to: {latex_path}")
    print(f"Saved figure to: {fig_path}")


if __name__ == "__main__":
    main()