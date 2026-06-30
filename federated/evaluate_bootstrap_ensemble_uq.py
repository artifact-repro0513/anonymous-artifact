from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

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
    protocol_eval_arrays,
    selected_scenarios,
)

N_ENSEMBLE = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ICSE UQ baselines.")
    parser.add_argument("--dataset", choices=["native", "chuc", "support2"], default=None)
    parser.add_argument(
        "--partition",
        choices=["native", "iid", "label_skew", "feature_skew"],
        default=None,
    )
    parser.add_argument("--feature-column", default=None)
    parser.add_argument("--n-clients", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-ensemble", type=int, default=N_ENSEMBLE)
    return parser.parse_args()


def entropy(probs: np.ndarray) -> np.ndarray:
    return -np.sum(probs * np.log(probs + 1e-12), axis=-1)


def train_logistic(X: np.ndarray, y: np.ndarray, seed: int) -> LogisticRegression:
    model = LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs", random_state=seed)
    model.fit(X, y)
    return model


def bootstrap_probs(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, n_models: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    probs = []
    for idx in range(n_models):
        sample_idx = rng.choice(len(X_train), size=len(X_train), replace=True)
        X_boot = X_train[sample_idx]
        y_boot = y_train[sample_idx]
        if len(np.unique(y_boot)) < 2:
            X_boot = X_train
            y_boot = y_train
        probs.append(train_logistic(X_boot, y_boot, seed + idx).predict_proba(X_eval))
    return np.stack(probs, axis=0).astype(np.float32)


def method_row(
    scenario: Scenario,
    seed: int,
    method: str,
    family: str,
    errors: np.ndarray,
    scores: np.ndarray,
    higher_is_more_reliable: bool,
    n_ensemble: int,
) -> dict:
    metrics = detection_metrics(errors, scores, higher_is_more_reliable=higher_is_more_reliable)
    return {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "method": method,
        "family": family,
        "n_ensemble": n_ensemble,
        "higher_is_more_reliable": higher_is_more_reliable,
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "risk_at_5": metrics["risk_at_5"],
    }


def evaluate_scenario_seed(scenario: Scenario, seed: int, n_ensemble: int) -> list[dict]:
    protocols, loaded_suffix = build_protocols(scenario, seed)
    if loaded_suffix != scenario.scenario:
        raise ValueError(f"Scenario mismatch: expected {scenario.scenario}, got {loaded_suffix}")
    arrays = protocol_eval_arrays(protocols)
    errors = arrays["errors"]
    rows = [
        method_row(scenario, seed, "pmax", "confidence", errors, arrays["pmax"], True, 1),
        method_row(scenario, seed, "entropy", "confidence", errors, arrays["entropy"], False, 1),
        method_row(scenario, seed, "margin", "confidence", errors, arrays["margin"], True, 1),
    ]

    member_probs_all = []
    for p in protocols:
        idx = p["sur_eval_idx"]
        member_probs_all.append(
            bootstrap_probs(
                p["X_base_scaled"],
                p["y_base"],
                p["X_eval_scaled"][idx],
                n_models=n_ensemble,
                seed=1000 + seed * 17 + int(p["client_id"]) * 101,
            )
        )
    member_probs = np.concatenate(member_probs_all, axis=1)
    mean_probs = member_probs.mean(axis=0)
    positive_var = member_probs[:, :, 1].var(axis=0)
    mean_var = member_probs.var(axis=0).mean(axis=1)
    rows.extend(
        [
            method_row(scenario, seed, "bootstrap_ensemble_pmax", "bootstrap_uq", errors, mean_probs.max(axis=1), True, n_ensemble),
            method_row(scenario, seed, "bootstrap_ensemble_entropy", "bootstrap_uq", errors, entropy(mean_probs), False, n_ensemble),
            method_row(scenario, seed, "bootstrap_ensemble_positive_variance", "bootstrap_uq", errors, positive_var, False, n_ensemble),
            method_row(scenario, seed, "bootstrap_ensemble_mean_variance", "bootstrap_uq", errors, mean_var, False, n_ensemble),
        ]
    )
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auroc", "auprc", "risk_at_5"]
    summary = df.groupby(["scenario", "method"], sort=False)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns]
    return summary


def main() -> None:
    args = parse_args()
    output_dir, table_dir, _ = ensure_dirs()
    seeds = [args.seed] if args.seed is not None else SEEDS
    scenarios = selected_scenarios(args.dataset, args.partition, args.feature_column)
    if not scenarios:
        raise ValueError("No scenarios match the requested filters.")

    rows = []
    for scenario in scenarios:
        scenario = Scenario(scenario.scenario, scenario.dataset, scenario.partition, scenario.feature_column, args.n_clients)
        for seed in seeds:
            print(f"Evaluating ICSE UQ baselines: {scenario.scenario} seed {seed}")
            rows.extend(evaluate_scenario_seed(scenario, seed, args.n_ensemble))

    per_seed = pd.DataFrame(rows)
    per_seed_path = table_dir / "icse_uq_baselines_per_seed.csv"
    summary_path = table_dir / "icse_uq_baselines_5seed_summary.csv"
    json_path = output_dir / "icse_uq_baselines_metrics.json"
    per_seed.to_csv(per_seed_path, index=False)
    summary = summarize(per_seed)
    summary.to_csv(summary_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_ensemble": args.n_ensemble,
                "seeds": seeds,
                "scenarios": [s.scenario for s in scenarios],
                "summary": summary.to_dict(orient="records"),
            },
            f,
            indent=2,
        )
    print(f"Saved ICSE UQ per-seed table: {per_seed_path}")
    print(f"Saved ICSE UQ summary: {summary_path}")


if __name__ == "__main__":
    main()

