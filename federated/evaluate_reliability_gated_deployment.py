from __future__ import annotations

from pathlib import Path
import argparse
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
    SCENARIOS,
    SEEDS,
    Scenario,
    build_protocols,
    detection_metrics,
    ensure_dirs,
    load_federated_surrogate,
    predict_surrogate,
    protocol_eval_arrays,
    selected_scenarios,
    set_seed,
)

BUDGETS = [0.05, 0.10, 0.20]
REPRESENTATIVE_SCENARIOS = {"native", "chuc_iid", "support2_iid", "support2_feature_skew_ca"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate reliability-gated deployment review budgets."
    )
    parser.add_argument("--dataset", choices=["native", "chuc", "support2"], default=None)
    parser.add_argument(
        "--partition",
        choices=["native", "iid", "label_skew", "feature_skew"],
        default=None,
    )
    parser.add_argument("--feature-column", default=None)
    parser.add_argument("--n-clients", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow-missing-fedavg", action="store_true")
    return parser.parse_args()


def gated_metrics(errors: np.ndarray, reliability: np.ndarray) -> dict[str, float]:
    order = np.argsort(reliability)
    total_errors = max(1, int(errors.sum()))
    rows: dict[str, float] = {}
    residual_curve = []
    coverage_grid = np.linspace(0.0, 0.5, 51)
    for budget in BUDGETS:
        n_flagged = max(1, int(np.ceil(len(errors) * budget)))
        flagged = order[:n_flagged]
        kept = order[n_flagged:]
        pct = int(round(budget * 100))
        rows[f"error_captured_at_{pct}"] = float(errors[flagged].sum() / total_errors)
        rows[f"precision_of_flagged_at_{pct}"] = float(errors[flagged].mean())
        rows[f"residual_error_rate_after_reject_{pct}"] = (
            float(errors[kept].mean()) if len(kept) else 0.0
        )
    for budget in coverage_grid:
        n_flagged = int(np.ceil(len(errors) * budget))
        kept = order[n_flagged:]
        residual_curve.append(float(errors[kept].mean()) if len(kept) else 0.0)
    baseline_error = float(errors.mean())
    risk_coverage_auc = float(np.trapezoid(residual_curve, coverage_grid) / coverage_grid[-1])
    excess_curve = np.maximum(np.asarray(residual_curve) - baseline_error, 0.0)
    rows["risk_coverage_auc"] = risk_coverage_auc
    rows["excess_risk_coverage_auc"] = float(np.trapezoid(excess_curve, coverage_grid) / coverage_grid[-1])
    return rows


def method_row(
    scenario: Scenario,
    seed: int,
    method: str,
    errors: np.ndarray,
    reliability: np.ndarray,
) -> dict:
    det = detection_metrics(errors, reliability)
    row = {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "method": method,
        "auroc": det["auroc"],
        "auprc": det["auprc"],
    }
    row.update(gated_metrics(errors, reliability))
    return row


def evaluate_scenario_seed(
    scenario: Scenario,
    seed: int,
    device: str,
    allow_missing_fedavg: bool,
) -> tuple[list[dict], pd.DataFrame | None]:
    set_seed(seed)
    protocols, loaded_suffix = build_protocols(scenario, seed)
    if loaded_suffix != scenario.scenario:
        raise ValueError(f"Scenario mismatch: expected {scenario.scenario}, got {loaded_suffix}")
    arrays = protocol_eval_arrays(protocols)
    errors = arrays["errors"]

    structural_candidates = {
        "original_feature_teacher": arrays["original_teacher"],
        "hash_teacher": arrays["hash_teacher"],
    }
    best_structural_name, best_structural_scores = max(
        structural_candidates.items(),
        key=lambda item: detection_metrics(errors, item[1])["auroc"],
    )
    methods = {
        "pmax": arrays["pmax"],
        "entropy": -arrays["entropy"],
        "margin": arrays["margin"],
        "teacher": arrays["hash_teacher"],
        "best_structural_baseline": best_structural_scores,
    }
    try:
        fedavg_model = load_federated_surrogate(scenario.scenario, seed, device=device)
        methods["federated_surrogate"] = predict_surrogate(
            fedavg_model,
            arrays["X_eval_scaled"],
            device=device,
        )
    except FileNotFoundError:
        if not allow_missing_fedavg:
            raise
        print(f"Warning: missing FedAvg checkpoint for {scenario.scenario} seed {seed}; skipping surrogate.")

    rows = [method_row(scenario, seed, method, errors, scores) for method, scores in methods.items()]
    for row in rows:
        if row["method"] == "best_structural_baseline":
            row["selected_structural_baseline"] = best_structural_name
        else:
            row["selected_structural_baseline"] = ""

    curve_df = None
    if scenario.scenario in REPRESENTATIVE_SCENARIOS and seed == 42:
        grid = np.linspace(0.0, 0.5, 51)
        curve_rows = []
        for method, scores in methods.items():
            order = np.argsort(scores)
            for budget in grid:
                n_flagged = int(np.ceil(len(errors) * budget))
                kept = order[n_flagged:]
                curve_rows.append(
                    {
                        "scenario": scenario.scenario,
                        "method": method,
                        "review_budget": float(budget),
                        "residual_error_rate": float(errors[kept].mean()) if len(kept) else 0.0,
                    }
                )
        curve_df = pd.DataFrame(curve_rows)
    return rows, curve_df


def plot_rejection_curves(curves: pd.DataFrame, path: Path) -> None:
    if plt is None or curves.empty:
        return
    fig, axes = plt.subplots(1, len(REPRESENTATIVE_SCENARIOS), figsize=(14, 3.4), sharey=True)
    ordered = ["native", "chuc_iid", "support2_iid", "support2_feature_skew_ca"]
    for ax, scenario in zip(axes, ordered):
        sdf = curves[curves["scenario"] == scenario]
        for method in ["pmax", "teacher", "federated_surrogate", "best_structural_baseline"]:
            mdf = sdf[sdf["method"] == method]
            if not mdf.empty:
                ax.plot(mdf["review_budget"] * 100, mdf["residual_error_rate"], label=method)
        ax.set_title(scenario)
        ax.set_xlabel("Review budget (%)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Residual error rate")
    handles, labels = [], []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        handles.extend(ax_handles)
        labels.extend(ax_labels)
    if handles:
        unique = dict(zip(labels, handles))
        axes[-1].legend(unique.values(), unique.keys(), loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _, table_dir, figure_dir = ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [args.seed] if args.seed is not None else SEEDS
    scenarios = selected_scenarios(args.dataset, args.partition, args.feature_column)
    if not scenarios:
        raise ValueError("No scenarios match the requested filters.")

    rows = []
    curves = []
    for scenario in scenarios:
        scenario = Scenario(
            scenario.scenario,
            scenario.dataset,
            scenario.partition,
            scenario.feature_column,
            args.n_clients,
        )
        for seed in seeds:
            print(f"Evaluating deployment-gated reliability: {scenario.scenario} seed {seed}")
            scenario_rows, curve_df = evaluate_scenario_seed(
                scenario,
                seed,
                device=device,
                allow_missing_fedavg=args.allow_missing_fedavg,
            )
            rows.extend(scenario_rows)
            if curve_df is not None:
                curves.append(curve_df)

    per_seed = pd.DataFrame(rows)
    per_seed_path = table_dir / "icse_deployment_gated_per_seed.csv"
    per_seed.to_csv(per_seed_path, index=False)

    metric_cols = [
        "error_captured_at_5",
        "error_captured_at_10",
        "error_captured_at_20",
        "precision_of_flagged_at_5",
        "precision_of_flagged_at_10",
        "precision_of_flagged_at_20",
        "residual_error_rate_after_reject_5",
        "residual_error_rate_after_reject_10",
        "residual_error_rate_after_reject_20",
        "risk_coverage_auc",
        "excess_risk_coverage_auc",
    ]
    summary = (
        per_seed.groupby(["scenario", "method"], sort=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns
    ]
    summary_path = table_dir / "icse_deployment_gated_5seed_summary.csv"
    summary.to_csv(summary_path, index=False)

    if curves:
        curve_df = pd.concat(curves, ignore_index=True)
        plot_rejection_curves(
            curve_df,
            figure_dir / "icse_deployment_gated_rejection_curves.png",
        )

    print(f"Saved per-seed deployment table: {per_seed_path}")
    print(f"Saved five-seed deployment summary: {summary_path}")


if __name__ == "__main__":
    main()
