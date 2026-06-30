from __future__ import annotations

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch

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
    regression_metrics,
    selected_scenarios,
    set_seed,
    summarize_metric_table,
)
from federated.reliability import compute_hash_classaware_reliability  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate centralized oracle teacher gaps for ICSE experiments."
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


def centralized_oracle_teacher(protocols: list[dict]) -> np.ndarray:
    X_base = np.vstack([p["X_base_raw"] for p in protocols]).astype(np.float32)
    y_base = np.concatenate([p["y_base"] for p in protocols]).astype(np.int64)
    X_eval = np.vstack([p["X_eval_raw"][p["sur_eval_idx"]] for p in protocols]).astype(np.float32)
    query_pred = np.concatenate([p["preds"][p["sur_eval_idx"]] for p in protocols]).astype(np.int64)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_base_i = imputer.fit_transform(X_base)
    X_eval_i = imputer.transform(X_eval)
    X_base_scaled = scaler.fit_transform(X_base_i).astype(np.float32)
    X_eval_scaled = scaler.transform(X_eval_i).astype(np.float32)
    return compute_hash_classaware_reliability(
        X_train_scaled=X_base_scaled,
        y_train=y_base,
        X_query_scaled=X_eval_scaled,
        query_pred=query_pred,
        k=10,
        postprocess=True,
    ).astype(np.float32)


def corr(reference: np.ndarray, scores: np.ndarray, name: str) -> dict[str, float]:
    metrics = regression_metrics(reference, scores)
    return {
        f"{name}_pearson_to_oracle": metrics["pearson"],
        f"{name}_spearman_to_oracle": metrics["spearman"],
    }


def evaluate_scenario_seed(
    scenario: Scenario,
    seed: int,
    device: str,
    allow_missing_fedavg: bool,
) -> dict:
    set_seed(seed)
    protocols, loaded_suffix = build_protocols(scenario, seed)
    if loaded_suffix != scenario.scenario:
        raise ValueError(f"Scenario mismatch: expected {scenario.scenario}, got {loaded_suffix}")

    arrays = protocol_eval_arrays(protocols)
    errors = arrays["errors"]
    pmax = arrays["pmax"]
    local_teacher = arrays["hash_teacher"]
    oracle = centralized_oracle_teacher(protocols)

    try:
        fedavg_model = load_federated_surrogate(scenario.scenario, seed, device=device)
        surrogate = predict_surrogate(fedavg_model, arrays["X_eval_scaled"], device=device)
    except FileNotFoundError:
        if not allow_missing_fedavg:
            raise
        surrogate = np.full_like(local_teacher, np.nan, dtype=np.float32)
        print(f"Warning: missing FedAvg checkpoint for {scenario.scenario} seed {seed}; surrogate gaps set to NaN.")

    oracle_auroc = detection_metrics(errors, oracle)["auroc"]
    local_auroc = detection_metrics(errors, local_teacher)["auroc"]
    pmax_auroc = detection_metrics(errors, pmax)["auroc"]
    surrogate_auroc = (
        detection_metrics(errors, surrogate)["auroc"] if np.isfinite(surrogate).all() else np.nan
    )

    row = {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "centralized_oracle_teacher_auroc": oracle_auroc,
        "local_teacher_auroc": local_auroc,
        "federated_surrogate_auroc": surrogate_auroc,
        "pmax_auroc": pmax_auroc,
        "oracle_minus_local_teacher_gap": oracle_auroc - local_auroc,
        "oracle_minus_surrogate_gap": oracle_auroc - surrogate_auroc,
        "local_teacher_minus_surrogate_gap": local_auroc - surrogate_auroc,
    }
    row.update(corr(oracle, local_teacher, "local_teacher"))
    if np.isfinite(surrogate).all():
        row.update(corr(oracle, surrogate, "surrogate"))
    else:
        row.update({"surrogate_pearson_to_oracle": np.nan, "surrogate_spearman_to_oracle": np.nan})
    return row


def main() -> None:
    args = parse_args()
    _, table_dir, _ = ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [args.seed] if args.seed is not None else SEEDS
    scenarios = selected_scenarios(args.dataset, args.partition, args.feature_column)
    if not scenarios:
        raise ValueError("No scenarios match the requested filters.")

    rows = []
    for scenario in scenarios:
        scenario = Scenario(
            scenario.scenario,
            scenario.dataset,
            scenario.partition,
            scenario.feature_column,
            args.n_clients,
        )
        for seed in seeds:
            print(f"Evaluating ICSE oracle gap: {scenario.scenario} seed {seed}")
            rows.append(
                evaluate_scenario_seed(
                    scenario,
                    seed,
                    device=device,
                    allow_missing_fedavg=args.allow_missing_fedavg,
                )
            )

    per_seed = pd.DataFrame(rows)
    per_seed_path = table_dir / "icse_oracle_gap_per_seed.csv"
    per_seed.to_csv(per_seed_path, index=False)

    metric_cols = [
        "centralized_oracle_teacher_auroc",
        "local_teacher_auroc",
        "federated_surrogate_auroc",
        "pmax_auroc",
        "oracle_minus_local_teacher_gap",
        "oracle_minus_surrogate_gap",
        "local_teacher_minus_surrogate_gap",
        "local_teacher_pearson_to_oracle",
        "local_teacher_spearman_to_oracle",
        "surrogate_pearson_to_oracle",
        "surrogate_spearman_to_oracle",
    ]
    summary = summarize_metric_table(per_seed, ["scenario"], metric_cols)
    summary_path = table_dir / "icse_oracle_gap_5seed_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved per-seed ICSE oracle gap: {per_seed_path}")
    print(f"Saved five-seed ICSE oracle gap summary: {summary_path}")


if __name__ == "__main__":
    main()

