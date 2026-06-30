from __future__ import annotations

from pathlib import Path
import argparse
import copy
import sys

import numpy as np
import pandas as pd
import torch

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from federated.icse_utils import (  # noqa: E402
    SEEDS,
    Scenario,
    SurrogateMLP,
    detection_metrics,
    ensure_dirs,
    load_scenario_clients_with_alpha,
    predict_surrogate,
    regression_metrics,
    set_seed,
    train_base_protocol,
)

ALPHAS = [10.0, 1.0, 0.5, 0.1]
DATASETS = [
    Scenario("chuc_label_skew", "chuc", "label_skew", None),
    Scenario("support2_label_skew", "support2", "label_skew", None),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICSE label-skew strength analysis.")
    parser.add_argument("--dataset", choices=["chuc", "support2"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--alphas", nargs="*", type=float, default=ALPHAS)
    return parser.parse_args()


def local_train_one_round(model, X, y, local_epochs, device):
    local_model = copy.deepcopy(model).to(device)
    opt = torch.optim.Adam(local_model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    ds = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    loader = torch.utils.data.DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)
    for _ in range(local_epochs):
        local_model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(local_model(xb), yb)
            loss.backward()
            opt.step()
    return local_model.state_dict(), len(X)


def train_fedavg(local_data: list[dict], seed: int, rounds: int, local_epochs: int, device: str):
    set_seed(seed)
    input_dim = local_data[0]["X_train"].shape[1]
    model = SurrogateMLP(input_dim=input_dim).to(device)
    for _ in range(rounds):
        states = []
        weights = []
        for data in local_data:
            state, weight = local_train_one_round(
                model,
                data["X_train"],
                data["R_train"],
                local_epochs=local_epochs,
                device=device,
            )
            states.append(state)
            weights.append(weight)
        total = float(sum(weights))
        avg = copy.deepcopy(states[0])
        for key in avg:
            avg[key] = sum(state[key] * (weight / total) for state, weight in zip(states, weights))
        model.load_state_dict(avg)
    return model


def evaluate_dataset_alpha(scenario: Scenario, alpha: float, seed: int, args, device: str) -> dict:
    scenario = Scenario(scenario.scenario, scenario.dataset, scenario.partition, scenario.feature_column, args.n_clients)
    clients, _ = load_scenario_clients_with_alpha(scenario, seed, label_skew_alpha=alpha)
    protocols = [train_base_protocol(client, seed) for client in clients]

    local_data = []
    for p in protocols:
        local_data.append(
            {
                "X_train": p["X_eval_scaled"][p["sur_train_idx"]],
                "R_train": p["hash_teacher"][p["sur_train_idx"]],
                "X_eval": p["X_eval_scaled"][p["sur_eval_idx"]],
                "R_eval": p["hash_teacher"][p["sur_eval_idx"]],
            }
        )
    fedavg = train_fedavg(local_data, seed, args.rounds, args.local_epochs, device)

    errors = np.concatenate([p["errors"][p["sur_eval_idx"]] for p in protocols])
    pmax = np.concatenate([p["pmax"][p["sur_eval_idx"]] for p in protocols])
    teacher = np.concatenate([p["hash_teacher"][p["sur_eval_idx"]] for p in protocols])
    X_eval = np.vstack([d["X_eval"] for d in local_data]).astype(np.float32)
    surrogate = predict_surrogate(fedavg, X_eval, device=device)

    pos_rates = np.asarray([client["y"].mean() for client in clients], dtype=float)
    sizes = np.asarray([len(client["y"]) for client in clients], dtype=int)
    pmax_m = detection_metrics(errors, pmax)
    teacher_m = detection_metrics(errors, teacher)
    surrogate_m = detection_metrics(errors, surrogate)
    reg = regression_metrics(teacher, surrogate)
    return {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "label_skew_alpha": alpha,
        "pmax_auroc": pmax_m["auroc"],
        "teacher_auroc": teacher_m["auroc"],
        "federated_surrogate_auroc": surrogate_m["auroc"],
        "surrogate_r2_to_teacher": reg["r2"],
        "pearson_to_teacher": reg["pearson"],
        "spearman_to_teacher": reg["spearman"],
        "teacher_surrogate_auroc_gap": teacher_m["auroc"] - surrogate_m["auroc"],
        "client_positive_rate_variance": float(pos_rates.var()),
        "min_client_positive_rate": float(pos_rates.min()),
        "max_client_positive_rate": float(pos_rates.max()),
        "min_client_sample_size": int(sizes.min()),
        "max_client_sample_size": int(sizes.max()),
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "pmax_auroc",
        "teacher_auroc",
        "federated_surrogate_auroc",
        "surrogate_r2_to_teacher",
        "pearson_to_teacher",
        "spearman_to_teacher",
        "teacher_surrogate_auroc_gap",
        "client_positive_rate_variance",
        "min_client_positive_rate",
        "max_client_positive_rate",
        "min_client_sample_size",
        "max_client_sample_size",
    ]
    agg = df.groupby(["dataset", "label_skew_alpha"], sort=False)[metrics].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in agg.columns]
    return agg


def plot_dataset(summary: pd.DataFrame, dataset: str, path: Path) -> None:
    if plt is None:
        return
    sdf = summary[summary["dataset"] == dataset].sort_values("label_skew_alpha")
    if sdf.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), sharex=True)
    plots = [
        ("federated_surrogate_auroc_mean", "Surrogate AUROC"),
        ("teacher_surrogate_auroc_gap_mean", "Teacher-surrogate AUROC gap"),
        ("surrogate_r2_to_teacher_mean", "Surrogate R2"),
        ("client_positive_rate_variance_mean", "Client positive-rate variance"),
    ]
    for ax, (col, title) in zip(axes.ravel(), plots):
        ax.plot(sdf["label_skew_alpha"], sdf[col], marker="o")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.supxlabel("Dirichlet alpha (lower = stronger skew)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _, table_dir, figure_dir = ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [args.seed] if args.seed is not None else SEEDS
    scenarios = [s for s in DATASETS if args.dataset is None or s.dataset == args.dataset]

    rows = []
    for scenario in scenarios:
        for alpha in args.alphas:
            for seed in seeds:
                print(f"Heterogeneity strength: {scenario.dataset} alpha={alpha} seed={seed}")
                rows.append(evaluate_dataset_alpha(scenario, alpha, seed, args, device))

    per_seed = pd.DataFrame(rows)
    per_seed_path = table_dir / "icse_heterogeneity_strength_per_seed.csv"
    per_seed.to_csv(per_seed_path, index=False)
    summary = summarize(per_seed)
    summary_path = table_dir / "icse_heterogeneity_strength_5seed_summary.csv"
    summary.to_csv(summary_path, index=False)
    plot_dataset(summary, "chuc", figure_dir / "icse_heterogeneity_strength_chuc.png")
    plot_dataset(summary, "support2", figure_dir / "icse_heterogeneity_strength_support2.png")
    print(f"Saved heterogeneity per-seed table: {per_seed_path}")
    print(f"Saved heterogeneity summary: {summary_path}")


if __name__ == "__main__":
    main()

