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

from federated.icse_utils import ensure_dirs  # noqa: E402


def fmt(mean, std) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        std = 0.0
    return f"{float(mean):.3f} ± {float(std):.3f}"


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"Warning: missing input table: {path}")
        return None
    return pd.read_csv(path)


def build_main_detection(table_dir: Path) -> None:
    df = read_csv(table_dir / "main_5seed_summary.csv")
    if df is None:
        return
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "scenario": r["scenario"],
                "pmax_AUROC": fmt(r["pmax_AUROC_mean"], r["pmax_AUROC_std"]),
                "teacher_AUROC": fmt(r["teacher_AUROC_mean"], r["teacher_AUROC_std"]),
                "surrogate_AUROC": fmt(r["surrogate_AUROC_mean"], r["surrogate_AUROC_std"]),
                "pmax_AUPRC": fmt(r["pmax_AUPRC_mean"], r["pmax_AUPRC_std"]),
                "teacher_AUPRC": fmt(r["teacher_AUPRC_mean"], r["teacher_AUPRC_std"]),
                "surrogate_AUPRC": fmt(r["surrogate_AUPRC_mean"], r["surrogate_AUPRC_std"]),
                "pmax_Risk@5": fmt(r["pmax_Risk@5_mean"], r["pmax_Risk@5_std"]),
                "teacher_Risk@5": fmt(r["teacher_Risk@5_mean"], r["teacher_Risk@5_std"]),
                "surrogate_Risk@5": fmt(r["surrogate_Risk@5_mean"], r["surrogate_Risk@5_std"]),
            }
        )
    out = table_dir / "icse_table_main_detection.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def build_ablation(table_dir: Path) -> None:
    df = read_csv(table_dir / "icse_ablation_5seed_summary.csv")
    if df is None:
        return
    methods = [
        "local_only_surrogate",
        "federated_surrogate",
        "direct_teacher",
        "original_feature_teacher",
        "hash_teacher",
        "pooled_or_centralized_surrogate",
    ]
    df = df[df["method"].isin(methods)].copy()
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "scenario": r["scenario"],
                "method": r["method"],
                "AUROC": fmt(r["mean_auroc"], r["std_auroc"]),
                "AUPRC": fmt(r["mean_auprc"], r["std_auprc"]),
                "Risk@5": fmt(r["mean_risk_at_5"], r["std_risk_at_5"]),
                "R2_to_teacher": fmt(r["mean_r2_to_teacher"], r["std_r2_to_teacher"]),
                "Pearson_to_teacher": fmt(r["mean_pearson_to_teacher"], r["std_pearson_to_teacher"]),
            }
        )
    out = table_dir / "icse_table_ablation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def build_oracle_gap(table_dir: Path) -> None:
    df = read_csv(table_dir / "icse_oracle_gap_5seed_summary.csv")
    if df is None:
        return
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "scenario": r["scenario"],
                "centralized_oracle_AUROC": fmt(
                    r["mean_centralized_oracle_teacher_auroc"],
                    r["std_centralized_oracle_teacher_auroc"],
                ),
                "local_teacher_AUROC": fmt(r["mean_local_teacher_auroc"], r["std_local_teacher_auroc"]),
                "surrogate_AUROC": fmt(
                    r["mean_federated_surrogate_auroc"],
                    r["std_federated_surrogate_auroc"],
                ),
                "oracle_minus_local": fmt(
                    r["mean_oracle_minus_local_teacher_gap"],
                    r["std_oracle_minus_local_teacher_gap"],
                ),
                "oracle_minus_surrogate": fmt(
                    r["mean_oracle_minus_surrogate_gap"],
                    r["std_oracle_minus_surrogate_gap"],
                ),
                "local_minus_surrogate": fmt(
                    r["mean_local_teacher_minus_surrogate_gap"],
                    r["std_local_teacher_minus_surrogate_gap"],
                ),
            }
        )
    out = table_dir / "icse_table_oracle_gap.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def build_heterogeneity(table_dir: Path) -> None:
    df = read_csv(table_dir / "icse_heterogeneity_strength_5seed_summary.csv")
    if df is None:
        return
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "dataset": r.get("dataset", ""),
                "alpha": r.get("label_skew_alpha", ""),
                "surrogate_AUROC": fmt(r.get("mean_federated_surrogate_auroc"), r.get("std_federated_surrogate_auroc")),
                "teacher_surrogate_gap": fmt(r.get("mean_teacher_surrogate_auroc_gap"), r.get("std_teacher_surrogate_auroc_gap")),
                "surrogate_R2": fmt(r.get("mean_surrogate_r2_to_teacher"), r.get("std_surrogate_r2_to_teacher")),
                "positive_rate_variance": fmt(r.get("mean_client_positive_rate_variance"), r.get("std_client_positive_rate_variance")),
            }
        )
    out = table_dir / "icse_table_heterogeneity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def build_deployment(table_dir: Path) -> None:
    df = read_csv(table_dir / "icse_deployment_gated_5seed_summary.csv")
    if df is None:
        return
    keep = df[df["method"].isin(["pmax", "teacher", "federated_surrogate", "best_structural_baseline"])].copy()
    rows = []
    for _, r in keep.iterrows():
        rows.append(
            {
                "scenario": r["scenario"],
                "method": r["method"],
                "error_captured_5": fmt(r["error_captured_at_5_mean"], r["error_captured_at_5_std"]),
                "error_captured_10": fmt(r["error_captured_at_10_mean"], r["error_captured_at_10_std"]),
                "error_captured_20": fmt(r["error_captured_at_20_mean"], r["error_captured_at_20_std"]),
                "residual_error_5": fmt(
                    r["residual_error_rate_after_reject_5_mean"],
                    r["residual_error_rate_after_reject_5_std"],
                ),
                "residual_error_10": fmt(
                    r["residual_error_rate_after_reject_10_mean"],
                    r["residual_error_rate_after_reject_10_std"],
                ),
                "residual_error_20": fmt(
                    r["residual_error_rate_after_reject_20_mean"],
                    r["residual_error_rate_after_reject_20_std"],
                ),
            }
        )
    out = table_dir / "icse_table_deployment.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def main() -> None:
    _, table_dir, _ = ensure_dirs()
    build_main_detection(table_dir)
    build_ablation(table_dir)
    build_oracle_gap(table_dir)
    build_heterogeneity(table_dir)
    build_deployment(table_dir)


if __name__ == "__main__":
    main()

