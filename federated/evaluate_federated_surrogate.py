from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

try:
    from federated.reliability import compute_hash_classaware_reliability
except ModuleNotFoundError:
    from reliability import compute_hash_classaware_reliability
from federated.datasets import load_clients as load_experiment_clients


class SurrogateMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained federated surrogate reliability model."
    )
    parser.add_argument("--dataset", choices=["native", "chuc", "support2"], default="native")
    parser.add_argument(
        "--partition",
        choices=["native", "iid", "label_skew", "feature_skew"],
        default="native",
    )
    parser.add_argument("--feature-column", default=None)
    parser.add_argument("--n-clients", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-skew-alpha", type=float, default=0.4)
    parser.add_argument("--model-path", type=Path, default=None)
    return parser.parse_args()


def train_and_split(X, y, random_state=42):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_train_scaled = scaler.fit_transform(X_train_imputed).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_imputed).astype(np.float32)

    model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs"
    )
    model.fit(X_train_scaled, y_train)

    return model, scaler, X_train_scaled, X_val_scaled, y_train, y_val


def compute_classaware_reliability(
    X_train_scaled,
    y_train,
    X_val_scaled,
    val_pred,
    k=10
):
    return compute_hash_classaware_reliability(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_query_scaled=X_val_scaled,
        query_pred=val_pred,
        k=k,
    )


def misclassification_detection_metrics(error_labels, reliability_scores):
    # lower reliability -> more likely to be wrong
    error_scores = -reliability_scores

    auroc = roc_auc_score(error_labels, error_scores)
    auprc = average_precision_score(error_labels, error_scores)

    return {
        "AUROC": float(auroc),
        "AUPRC": float(auprc)
    }


def risk_at_k(errors, reliability_scores, k=0.05):
    n = len(reliability_scores)
    k_n = max(1, int(np.ceil(n * k)))

    idx = np.argsort(reliability_scores)[:k_n]
    return float(errors[idx].mean())


def surrogate_approximation_metrics(teacher_scores, surrogate_scores):
    pearson = pearsonr(teacher_scores, surrogate_scores)[0]
    spearman = spearmanr(teacher_scores, surrogate_scores)[0]
    r2 = r2_score(teacher_scores, surrogate_scores)
    mae = mean_absolute_error(teacher_scores, surrogate_scores)
    rmse = np.sqrt(mean_squared_error(teacher_scores, surrogate_scores))

    return {
        "Pearson": float(pearson),
        "Spearman": float(spearman),
        "R2": float(r2),
        "MAE": float(mae),
        "RMSE": float(rmse)
    }


def load_surrogate_model(model_path, device="cpu"):
    checkpoint = torch.load(model_path, map_location=device)
    model = SurrogateMLP(input_dim=checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_surrogate(model, X, device="cpu"):
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        pred = model(x_tensor).cpu().numpy()
    return pred

def plot_teacher_vs_surrogate_scatter(
    teacher_scores,
    surrogate_scores,
    save_path,
    title="Teacher vs Federated Surrogate Reliability"
):
    if plt is None:
        print("matplotlib is not installed; skip scatter plot.")
        return

    plt.figure(figsize=(6, 6))

    plt.scatter(teacher_scores, surrogate_scores, alpha=0.35, s=12)

    min_val = min(np.min(teacher_scores), np.min(surrogate_scores))
    max_val = max(np.max(teacher_scores), np.max(surrogate_scores))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    plt.xlabel("Teacher reliability")
    plt.ylabel("Federated surrogate reliability")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "artifacts" / "outputs"
    results_dir = project_root / "results" / "tables"
    figures_dir = project_root / "results" / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clients, dataset_spec = load_experiment_clients(
        dataset=args.dataset,
        partition=args.partition,
        n_clients=args.n_clients,
        feature_column=args.feature_column,
        seed=args.seed,
        label_skew_alpha=args.label_skew_alpha,
    )
    scenario = dataset_spec.suffix
    output_suffix = scenario if args.seed == 42 else f"{scenario}_seed{args.seed}"
    surrogate_path = args.model_path or (
        project_root
        / "artifacts"
        / "models"
        / f"surrogate_model_mlp_fedavg_classaware_{output_suffix}.pt"
    )
    surrogate_model = load_surrogate_model(surrogate_path, device=device)

    all_errors = []
    all_pmax = []
    all_teacher = []
    all_surrogate = []

    print("Evaluating federated hash-based surrogate reliability")
    print("=" * 60)

    for c in clients:
        model, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
            c["X"],
            c["y"],
            random_state=args.seed,
        )

        probs = model.predict_proba(X_val_scaled)
        preds = model.predict(X_val_scaled)

        p_max = probs.max(axis=1)

        teacher_reliability = compute_classaware_reliability(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            X_val_scaled=X_val_scaled,
            val_pred=preds,
            k=10
        )

        federated_surrogate_reliability = predict_surrogate(
            surrogate_model,
            X_val_scaled,
            device=device
        )

        errors = (preds != y_val).astype(int)

        all_errors.append(errors)
        all_pmax.append(p_max)
        all_teacher.append(teacher_reliability)
        all_surrogate.append(federated_surrogate_reliability)

        print(
            f"Client {c['client_id']} | {c['name']} | "
            f"val={len(y_val)} | errors={errors.sum()}"
        )

    all_errors = np.concatenate(all_errors)
    all_pmax = np.concatenate(all_pmax)
    all_teacher = np.concatenate(all_teacher)
    all_surrogate = np.concatenate(all_surrogate)

    plot_teacher_vs_surrogate_scatter(
        teacher_scores=all_teacher,
        surrogate_scores=all_surrogate,
        save_path=figures_dir / f"teacher_vs_federated_surrogate_scatter_mlp_fedavg_classaware_{output_suffix}.png")


    risk5_pmax = risk_at_k(all_errors, all_pmax, k=0.05)
    risk5_teacher = risk_at_k(all_errors, all_teacher, k=0.05)
    risk5_surrogate = risk_at_k(all_errors, all_surrogate, k=0.05)

    metrics = {
        "p_max": misclassification_detection_metrics(all_errors, all_pmax),
        "teacher_reliability": misclassification_detection_metrics(all_errors, all_teacher),
        "federated_surrogate_reliability": misclassification_detection_metrics(all_errors, all_surrogate),

        "surrogate_approximation": surrogate_approximation_metrics(
            all_teacher, all_surrogate
        ),

        "risk_at_5": {
            "p_max": float(risk5_pmax),
            "teacher_reliability": float(risk5_teacher),
            "federated_surrogate_reliability": float(risk5_surrogate)
        },

        "summary": {
            "dataset": dataset_spec.dataset,
            "partition": dataset_spec.partition,
            "feature_column": dataset_spec.feature_column,
            "scenario": scenario,
            "seed": args.seed,
            "label_skew_alpha": args.label_skew_alpha,
            "n_samples": int(len(all_errors)),
            "n_errors": int(all_errors.sum()),
            "error_rate": float(all_errors.mean())
        }
    }

    detection_df = pd.DataFrame([
        {
            "method": "p_max",
            "AUROC": metrics["p_max"]["AUROC"],
            "AUPRC": metrics["p_max"]["AUPRC"]
        },
        {
            "method": "teacher_reliability",
            "AUROC": metrics["teacher_reliability"]["AUROC"],
            "AUPRC": metrics["teacher_reliability"]["AUPRC"]
        },
        {
            "method": "federated_surrogate_reliability",
            "AUROC": metrics["federated_surrogate_reliability"]["AUROC"],
            "AUPRC": metrics["federated_surrogate_reliability"]["AUPRC"]
        }
    ])

    approx_df = pd.DataFrame([
        {
            "metric": "Pearson",
            "value": metrics["surrogate_approximation"]["Pearson"]
        },
        {
            "metric": "Spearman",
            "value": metrics["surrogate_approximation"]["Spearman"]
        },
        {
            "metric": "R2",
            "value": metrics["surrogate_approximation"]["R2"]
        },
        {
            "metric": "MAE",
            "value": metrics["surrogate_approximation"]["MAE"]
        },
        {
            "metric": "RMSE",
            "value": metrics["surrogate_approximation"]["RMSE"]
        }
    ])

    risk_df = pd.DataFrame([
        {
            "method": "p_max",
            "Risk@5%": risk5_pmax
        },
        {
            "method": "teacher_reliability",
            "Risk@5%": risk5_teacher
        },
        {
            "method": "federated_surrogate_reliability",
            "Risk@5%": risk5_surrogate
        }
    ])

    json_path = output_dir / f"federated_reliability_evaluation_mlp_fedavg_classaware_{output_suffix}.json"

    detection_csv_path = output_dir / f"misclassification_detection_metrics_mlp_fedavg_classaware_{output_suffix}.csv"
    detection_table_path = results_dir / f"federated_misclassification_detection_mlp_fedavg_classaware_{output_suffix}.csv"

    approx_csv_path = output_dir / f"surrogate_approximation_metrics_mlp_fedavg_classaware_{output_suffix}.csv"
    approx_table_path = results_dir / f"federated_surrogate_approximation_mlp_fedavg_classaware_{output_suffix}.csv"

    risk_csv_path = output_dir / f"risk_at_5_metrics_mlp_fedavg_classaware_{output_suffix}.csv"
    risk_table_path = results_dir / f"federated_risk_at_5_mlp_fedavg_classaware_{output_suffix}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    detection_df.to_csv(detection_csv_path, index=False)
    detection_df.to_csv(detection_table_path, index=False)

    approx_df.to_csv(approx_csv_path, index=False)
    approx_df.to_csv(approx_table_path, index=False)

    risk_df.to_csv(risk_csv_path, index=False)
    risk_df.to_csv(risk_table_path, index=False)

    print("\n[Misclassification Detection Comparison]")
    print(detection_df.to_string(index=False))

    print("\n[Surrogate Approximation Comparison]")
    print(approx_df.to_string(index=False))

    print("\n[High-Risk Prediction Identification]")
    print(risk_df.to_string(index=False))

    print("\nSummary:")
    print(json.dumps(metrics["summary"], indent=2))

    print(f"\nSaved JSON        : {json_path}")
    print(f"Saved Detection   : {detection_csv_path}")
    print(f"Saved Det. Table  : {detection_table_path}")
    print(f"Saved Approx CSV  : {approx_csv_path}")
    print(f"Saved Approx Table: {approx_table_path}")
    print(f"Saved Risk CSV    : {risk_csv_path}")
    print(f"Saved Risk Table  : {risk_table_path}")
