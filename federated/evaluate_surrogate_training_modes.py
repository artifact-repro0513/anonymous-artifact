from __future__ import annotations

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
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
    local_surrogate_datasets,
    predict_surrogate,
    protocol_eval_arrays,
    regression_metrics,
    selected_scenarios,
    set_seed,
    summarize_metric_table,
    train_mlp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ICSE surrogate-training ablation tables."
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
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--allow-missing-fedavg", action="store_true")
    return parser.parse_args()


def method_row(
    scenario: Scenario,
    seed: int,
    method: str,
    errors: np.ndarray,
    scores: np.ndarray,
    teacher_reference: np.ndarray,
    higher_is_more_reliable: bool = True,
) -> dict:
    det = detection_metrics(errors, scores, higher_is_more_reliable=higher_is_more_reliable)
    if np.array_equal(scores, teacher_reference):
        reg = {"r2": 1.0, "pearson": 1.0, "spearman": 1.0}
    else:
        reg = regression_metrics(teacher_reference, scores)
    return {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "method": method,
        "auroc": det["auroc"],
        "auprc": det["auprc"],
        "risk_at_5": det["risk_at_5"],
        "r2_to_teacher": reg["r2"],
        "pearson_to_teacher": reg["pearson"],
        "spearman_to_teacher": reg["spearman"],
    }


def evaluate_scenario_seed(
    scenario: Scenario,
    seed: int,
    device: str,
    epochs: int,
    allow_missing_fedavg: bool,
) -> list[dict]:
    set_seed(seed)
    protocols, loaded_suffix = build_protocols(scenario, seed)
    if loaded_suffix != scenario.scenario:
        raise ValueError(f"Scenario mismatch: expected {scenario.scenario}, got {loaded_suffix}")

    arrays = protocol_eval_arrays(protocols)
    local_data = local_surrogate_datasets(protocols)
    input_dim = local_data[0]["X_train"].shape[1]

    errors = arrays["errors"]
    hash_teacher = arrays["hash_teacher"]
    original_teacher = arrays["original_teacher"]
    X_eval_all = arrays["X_eval_scaled"]

    rows = [
        method_row(scenario, seed, "direct_teacher", errors, hash_teacher, hash_teacher),
        method_row(scenario, seed, "hash_teacher", errors, hash_teacher, hash_teacher),
        method_row(
            scenario,
            seed,
            "original_feature_teacher",
            errors,
            original_teacher,
            hash_teacher,
        ),
    ]

    local_scores = []
    for data in local_data:
        model = train_mlp(
            data["X_train"],
            data["R_train"],
            input_dim=input_dim,
            seed=seed + int(data["client_id"]),
            epochs=epochs,
            device=device,
        )
        local_scores.append(predict_surrogate(model, data["X_eval"], device=device))
    local_scores_all = np.concatenate(local_scores)
    rows.append(
        method_row(
            scenario,
            seed,
            "local_only_surrogate",
            errors,
            local_scores_all,
            hash_teacher,
        )
    )

    X_train_all = np.vstack([d["X_train"] for d in local_data]).astype(np.float32)
    y_train_all = np.concatenate([d["R_train"] for d in local_data]).astype(np.float32)
    pooled_model = train_mlp(
        X_train_all,
        y_train_all,
        input_dim=input_dim,
        seed=seed,
        epochs=epochs,
        batch_size=64,
        device=device,
    )
    pooled_scores = predict_surrogate(pooled_model, X_eval_all, device=device)
    rows.append(
        method_row(
            scenario,
            seed,
            "pooled_or_centralized_surrogate",
            errors,
            pooled_scores,
            hash_teacher,
        )
    )

    try:
        fedavg_model = load_federated_surrogate(scenario.scenario, seed, device=device)
        fedavg_scores = predict_surrogate(fedavg_model, X_eval_all, device=device)
        rows.append(
            method_row(
                scenario,
                seed,
                "federated_surrogate",
                errors,
                fedavg_scores,
                hash_teacher,
            )
        )
    except FileNotFoundError:
        if not allow_missing_fedavg:
            raise
        print(f"Warning: missing FedAvg checkpoint for {scenario.scenario} seed {seed}; skipping.")

    return rows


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
            print(f"Evaluating ICSE ablation: {scenario.scenario} seed {seed}")
            rows.extend(
                evaluate_scenario_seed(
                    scenario,
                    seed,
                    device=device,
                    epochs=args.epochs,
                    allow_missing_fedavg=args.allow_missing_fedavg,
                )
            )

    per_seed = pd.DataFrame(rows)
    per_seed_path = table_dir / "icse_ablation_per_seed.csv"
    per_seed.to_csv(per_seed_path, index=False)

    summary = summarize_metric_table(
        per_seed,
        group_cols=["scenario", "method"],
        metric_cols=[
            "auroc",
            "auprc",
            "risk_at_5",
            "r2_to_teacher",
            "pearson_to_teacher",
            "spearman_to_teacher",
        ],
    )
    summary = summary.rename(
        columns={
            "mean_auroc": "mean_auroc",
            "std_auroc": "std_auroc",
            "mean_auprc": "mean_auprc",
            "std_auprc": "std_auprc",
            "mean_risk_at_5": "mean_risk_at_5",
            "std_risk_at_5": "std_risk_at_5",
            "mean_r2_to_teacher": "mean_r2_to_teacher",
            "std_r2_to_teacher": "std_r2_to_teacher",
            "mean_pearson_to_teacher": "mean_pearson_to_teacher",
            "std_pearson_to_teacher": "std_pearson_to_teacher",
            "mean_spearman_to_teacher": "mean_spearman_to_teacher",
            "std_spearman_to_teacher": "std_spearman_to_teacher",
        }
    )
    summary_path = table_dir / "icse_ablation_5seed_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Saved per-seed ICSE ablation: {per_seed_path}")
    print(f"Saved five-seed ICSE ablation summary: {summary_path}")


if __name__ == "__main__":
    main()

