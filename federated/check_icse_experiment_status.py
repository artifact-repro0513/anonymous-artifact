from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from federated.icse_utils import SCENARIOS, SEEDS, ensure_dirs, scenario_output_suffix  # noqa: E402


def exists_any(paths: list[Path]) -> bool:
    return any(path.exists() for path in paths)


def csv_has_scenario_seed(path: Path, scenario: str, seed: int) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path, usecols=lambda col: col in {"scenario", "seed"})
    except Exception:
        return False
    if "scenario" not in df.columns or "seed" not in df.columns:
        return False
    return bool(((df["scenario"] == scenario) & (df["seed"] == seed)).any())


def label_diag_exists(path: Path, scenario: str, dataset: str, seed: int) -> bool:
    if csv_has_scenario_seed(path, scenario, seed):
        return True
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path, usecols=lambda col: col in {"dataset", "seed"})
    except Exception:
        return False
    if "dataset" not in df.columns or "seed" not in df.columns:
        return False
    return bool(((df["dataset"].astype(str).str.lower() == dataset) & (df["seed"] == seed)).any())


def check_status() -> pd.DataFrame:
    output_dir, table_dir, _ = ensure_dirs()
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            suffix = scenario_output_suffix(scenario.scenario, seed)
            file_checks = {
                "main_surrogate_exists": [
                    output_dir / f"federated_reliability_evaluation_mlp_fedavg_classaware_{suffix}.json",
                    table_dir / f"federated_misclassification_detection_mlp_fedavg_classaware_{suffix}.csv",
                ],
                "baseline_exists": [
                    output_dir / f"baseline_error_detection_metrics_{suffix}.json",
                    table_dir / f"baseline_error_detection_comparison_{suffix}.csv",
                ],
                "overhead_exists": [
                    table_dir / "overhead" / f"surrogate_training_overhead_{suffix}.json",
                    table_dir / "overhead" / f"surrogate_training_rounds_{suffix}.csv",
                ],
            }
            status = {name: exists_any(paths) for name, paths in file_checks.items()}
            status["training_mode_exists"] = csv_has_scenario_seed(
                table_dir / "icse_ablation_per_seed.csv",
                scenario.scenario,
                seed,
            )
            status["oracle_exists"] = csv_has_scenario_seed(
                table_dir / "icse_oracle_gap_per_seed.csv",
                scenario.scenario,
                seed,
            )
            status["bootstrap_uq_exists"] = csv_has_scenario_seed(
                table_dir / "icse_uq_baselines_per_seed.csv",
                scenario.scenario,
                seed,
            )
            status["label_skew_diag_exists"] = label_diag_exists(
                table_dir / "label_skew_client_diagnostics_per_seed.csv",
                scenario.scenario,
                scenario.dataset,
                seed,
            )
            if scenario.partition != "label_skew":
                status["label_skew_diag_exists"] = True

            missing = [name.replace("_exists", "") for name, ok in status.items() if not ok]
            rows.append(
                {
                    "scenario": scenario.scenario,
                    "dataset": scenario.dataset,
                    "partition": scenario.partition,
                    "feature_column": scenario.feature_column or "",
                    "seed": seed,
                    **status,
                    "missing_items": ";".join(missing),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    _, table_dir, _ = ensure_dirs()
    df = check_status()
    path = table_dir / "icse_experiment_status.csv"
    df.to_csv(path, index=False)

    missing = df[df["missing_items"].astype(str) != ""]
    print(f"Saved ICSE experiment status to: {path}")
    if missing.empty:
        print("All checked ICSE outputs are present.")
        return

    print(f"Missing outputs: {len(missing)} scenario/seed rows")
    for _, row in missing.head(50).iterrows():
        print(f"- {row['scenario']} seed {row['seed']}: {row['missing_items']}")
    if len(missing) > 50:
        print(f"... {len(missing) - 50} additional rows omitted; see CSV for details.")


if __name__ == "__main__":
    main()
