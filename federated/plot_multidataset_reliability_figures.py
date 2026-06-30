from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.datasets import load_clients  # noqa: E402
from federated.evaluate_federated_surrogate import SurrogateMLP, predict_surrogate  # noqa: E402
from federated.reliability import compute_hash_classaware_reliability  # noqa: E402


SEEDS = [42, 43, 44, 45, 46]
SCENARIOS = [
    {
        "label": "Native",
        "dataset": "native",
        "partition": "native",
        "feature_column": None,
        "n_clients": 4,
    },
    {
        "label": "CHUC-IID",
        "dataset": "chuc",
        "partition": "iid",
        "feature_column": None,
        "n_clients": 4,
    },
    {
        "label": "SUPPORT2-IID",
        "dataset": "support2",
        "partition": "iid",
        "feature_column": None,
        "n_clients": 4,
    },
]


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
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train)).astype(np.float32)
    X_val_scaled = scaler.transform(imputer.transform(X_val)).astype(np.float32)
    model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
    )
    model.fit(X_train_scaled, y_train)
    return model, X_train_scaled, X_val_scaled, y_train, y_val


def load_model(model_path: Path, device: str):
    checkpoint = torch.load(model_path, map_location=device)
    model = SurrogateMLP(input_dim=checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def scenario_records(scenario: dict, seed: int, device: str) -> pd.DataFrame:
    clients, spec = load_clients(
        dataset=scenario["dataset"],
        partition=scenario["partition"],
        n_clients=scenario["n_clients"],
        feature_column=scenario["feature_column"],
        seed=seed,
    )
    suffix = spec.suffix if seed == 42 else f"{spec.suffix}_seed{seed}"
    model_path = (
        PROJECT_ROOT
        / "artifacts"
        / "models"
        / f"surrogate_model_mlp_fedavg_classaware_{suffix}.pt"
    )
    surrogate_model = load_model(model_path, device=device)

    rows = []
    for client in clients:
        model, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
            client["X"],
            client["y"],
            seed=seed,
        )
        probs = model.predict_proba(X_val_scaled)
        preds = model.predict(X_val_scaled)
        teacher = compute_hash_classaware_reliability(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            X_query_scaled=X_val_scaled,
            query_pred=preds,
            k=10,
        )
        surrogate = predict_surrogate(surrogate_model, X_val_scaled, device=device)
        errors = (preds != y_val).astype(int)
        for i in range(len(y_val)):
            rows.append(
                {
                    "scenario": scenario["label"],
                    "seed": seed,
                    "client_id": client["client_id"],
                    "error": int(errors[i]),
                    "pmax": float(probs[i].max()),
                    "teacher": float(teacher[i]),
                    "surrogate": float(surrogate[i]),
                }
            )
    return pd.DataFrame(rows)


def rejection_curve(errors: np.ndarray, reliability: np.ndarray, grid: np.ndarray) -> np.ndarray:
    order = np.argsort(reliability)
    n = len(errors)
    values = []
    for reject_frac in grid:
        drop = int(np.floor(n * reject_frac))
        keep = order[drop:]
        values.append(float(errors[keep].mean()) if len(keep) else np.nan)
    return np.array(values)


def plot_error_rejection(df: pd.DataFrame, out_path: Path):
    grid = np.linspace(0.0, 0.5, 51)
    methods = [
        ("pmax", "$p_{max}$", "#7a7a7a"),
        ("teacher", "Teacher", "#1f77b4"),
        ("surrogate", "Surrogate", "#d62728"),
    ]
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(12.5, 3.4), sharey=True)
    for ax, scenario in zip(axes, [s["label"] for s in SCENARIOS]):
        sdf = df[df["scenario"] == scenario]
        for col, label, color in methods:
            curves = []
            for _, seed_df in sdf.groupby("seed"):
                curves.append(rejection_curve(seed_df["error"].to_numpy(), seed_df[col].to_numpy(), grid))
            curves = np.vstack(curves)
            mean = np.nanmean(curves, axis=0)
            std = np.nanstd(curves, axis=0)
            ax.plot(grid * 100, mean, label=label, color=color, linewidth=2)
            ax.fill_between(grid * 100, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.set_title(scenario)
        ax.set_xlabel("Rejected lowest-reliability samples (%)")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Error rate among retained samples")
    axes[-1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(12.5, 5.4), sharey="row")
    for col_idx, scenario in enumerate([s["label"] for s in SCENARIOS]):
        sdf = df[df["scenario"] == scenario]
        for row_idx, (score_col, title) in enumerate([("teacher", "Teacher"), ("surrogate", "Surrogate")]):
            ax = axes[row_idx, col_idx]
            correct = sdf.loc[sdf["error"] == 0, score_col].to_numpy()
            incorrect = sdf.loc[sdf["error"] == 1, score_col].to_numpy()
            parts = ax.violinplot([correct, incorrect], positions=[0, 1], widths=0.75, showmeans=True)
            for body, color in zip(parts["bodies"], ["#2ca02c", "#d62728"]):
                body.set_facecolor(color)
                body.set_alpha(0.35)
                body.set_edgecolor("none")
            for key in ["cmeans", "cmins", "cmaxes", "cbars"]:
                parts[key].set_color("#333333")
                parts[key].set_linewidth(0.8)
            ax.set_xticks([0, 1], ["Correct", "Incorrect"])
            ax.set_title(f"{scenario}\n{title}" if row_idx == 0 else title)
            ax.grid(True, axis="y", alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel("Reliability score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(12.5, 3.6), sharex=True, sharey=True)
    rng = np.random.default_rng(7)
    for ax, scenario in zip(axes, [s["label"] for s in SCENARIOS]):
        sdf = df[df["scenario"] == scenario]
        if len(sdf) > 2500:
            sdf = sdf.iloc[rng.choice(len(sdf), size=2500, replace=False)]
        x = sdf["teacher"].to_numpy()
        y = sdf["surrogate"].to_numpy()
        r2 = r2_score(x, y) if np.std(x) > 0 and np.std(y) > 0 else np.nan
        ax.scatter(x, y, s=7, alpha=0.18, color="#1f77b4", edgecolors="none")
        lo = min(np.min(x), np.min(y))
        hi = max(np.max(x), np.max(y))
        ax.plot([lo, hi], [lo, hi], "--", color="#333333", linewidth=1)
        ax.set_title(f"{scenario}\n$R^2$={r2:.2f}")
        ax.set_xlabel("Teacher reliability")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Surrogate reliability")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = PROJECT_ROOT / "results" / "figures"
    table_dir = PROJECT_ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            print(f"Collecting {scenario['label']} seed {seed}")
            frames.append(scenario_records(scenario, seed, device=device))
    df = pd.concat(frames, ignore_index=True)
    raw_path = table_dir / "multidataset_reliability_plot_points.csv"
    df.to_csv(raw_path, index=False)

    plot_error_rejection(df, out_dir / "multidataset_error_rejection_curves.png")
    plot_distributions(df, out_dir / "multidataset_reliability_distributions.png")
    plot_scatter(df, out_dir / "multidataset_teacher_surrogate_scatter.png")
    print(f"Saved raw plot data: {raw_path}")


if __name__ == "__main__":
    main()
