from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from federated.reliability import (  # noqa: E402
    HASH_DIM,
    HASH_SEED,
    compute_hash_classaware_reliability,
    postprocess_reliability,
    pstable_hash,
)
from federated.datasets import load_clients as load_experiment_clients  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reliability baselines.")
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
    return parser.parse_args()


def train_and_split(X: np.ndarray, y: np.ndarray, random_state: int = 42):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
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
        solver="lbfgs",
    )
    model.fit(X_train_scaled, y_train)

    return model, X_train_scaled, X_val_scaled, y_train, y_val


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    return -np.sum(probs * np.log(probs + 1e-12), axis=1)


def confidence_margin(probs: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def risk_at_k(errors: np.ndarray, reliability_scores: np.ndarray, k: float) -> float:
    n_select = max(1, int(np.ceil(len(errors) * k)))
    idx = np.argsort(reliability_scores)[:n_select]
    return float(errors[idx].mean())


def detection_metrics(
    errors: np.ndarray,
    scores: np.ndarray,
    higher_is_more_reliable: bool,
) -> dict[str, float]:
    error_scores = -scores if higher_is_more_reliable else scores
    return {
        "AUROC": float(roc_auc_score(errors, error_scores)),
        "AUPRC": float(average_precision_score(errors, error_scores)),
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    # Small deterministic grid is enough for a baseline and avoids extra deps.
    temperatures = np.concatenate(
        [
            np.linspace(0.25, 2.0, 36),
            np.linspace(2.1, 10.0, 80),
        ]
    )
    best_t = 1.0
    best_loss = float("inf")
    for t in temperatures:
        probs = softmax(logits / t)
        loss = log_loss(y, probs, labels=np.array([0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return best_t


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def logit_scores(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    decision = model.decision_function(X)
    if decision.ndim == 1:
        return np.column_stack([-decision, decision])
    return decision


def compute_original_classaware_reliability(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_query_scaled: np.ndarray,
    query_pred: np.ndarray,
    k: int = 10,
    postprocess: bool = True,
) -> np.ndarray:
    reliabilities = []
    for x, pred_class in zip(X_query_scaled, query_pred):
        same_mask = y_train == pred_class
        other_mask = y_train != pred_class
        X_same = X_train_scaled[same_mask]
        X_other = X_train_scaled[other_mask]
        k_same = min(k, len(X_same))
        k_other = min(k, len(X_other))
        if k_same == 0 or k_other == 0:
            reliabilities.append(0.5)
            continue
        d_same = nearest_mean_distance(X_same, x, k_same)
        d_other = nearest_mean_distance(X_other, x, k_other)
        reliabilities.append(d_other / (d_same + d_other + 1e-8))

    scores = np.asarray(reliabilities, dtype=np.float32)
    return postprocess_reliability(scores) if postprocess else scores


def compute_classagnostic_density_reliability(
    X_train_scaled: np.ndarray,
    X_query_scaled: np.ndarray,
    k: int = 10,
    postprocess: bool = True,
) -> np.ndarray:
    k_eff = min(k, len(X_train_scaled))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(X_train_scaled)
    distances = nn.kneighbors(X_query_scaled, return_distance=True)[0].mean(axis=1)
    reliability = 1.0 / (distances + 1e-8)
    reliability = reliability.astype(np.float32)
    return postprocess_reliability(reliability) if postprocess else reliability


def compute_hash_density_reliability(
    X_train_scaled: np.ndarray,
    X_query_scaled: np.ndarray,
    k: int = 10,
    n_hash: int = HASH_DIM,
    seed: int = HASH_SEED,
    postprocess: bool = True,
) -> np.ndarray:
    X_train_hash = pstable_hash(X_train_scaled, n_hash=n_hash, seed=seed)
    X_query_hash = pstable_hash(X_query_scaled, n_hash=n_hash, seed=seed)
    return compute_classagnostic_density_reliability(
        X_train_hash,
        X_query_hash,
        k=k,
        postprocess=postprocess,
    )


def nearest_mean_distance(X_ref: np.ndarray, x: np.ndarray, k: int) -> float:
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_ref)
    return float(nn.kneighbors(x.reshape(1, -1), return_distance=True)[0].mean())


def evaluate(args: argparse.Namespace) -> dict:
    clients, dataset_spec = load_experiment_clients(
        dataset=args.dataset,
        partition=args.partition,
        n_clients=args.n_clients,
        feature_column=args.feature_column,
        seed=args.seed,
        label_skew_alpha=args.label_skew_alpha,
    )
    score_store: dict[str, dict] = {
        "p_max": {"scores": [], "higher_is_more_reliable": True, "family": "confidence"},
        "entropy": {"scores": [], "higher_is_more_reliable": False, "family": "confidence"},
        "margin": {"scores": [], "higher_is_more_reliable": True, "family": "confidence"},
        "local_temperature_scaled_pmax": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "calibration",
        },
        "original_feature_classaware_knn": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "structural",
        },
        "hash_classaware_knn": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "structural",
        },
        "hash_classaware_knn_no_postprocess": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "structural",
        },
        "original_feature_density_knn": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "structural",
        },
        "hash_density_knn": {
            "scores": [],
            "higher_is_more_reliable": True,
            "family": "structural",
        },
    }
    all_errors = []
    client_summaries = []

    print("Evaluating first-round FL-compatible baselines")
    print("=" * 70)
    for client in clients:
        model, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(
            client["X"],
            client["y"],
            random_state=args.seed,
        )
        probs = model.predict_proba(X_val_scaled)
        preds = model.predict(X_val_scaled)
        errors = (preds != y_val).astype(int)
        logits_train = logit_scores(model, X_train_scaled)
        logits_val = logit_scores(model, X_val_scaled)
        temperature = fit_temperature(logits_train, y_train)
        ts_probs = softmax(logits_val / temperature)

        scores = {
            "p_max": probs.max(axis=1),
            "entropy": predictive_entropy(probs),
            "margin": confidence_margin(probs),
            "local_temperature_scaled_pmax": ts_probs.max(axis=1),
            "original_feature_classaware_knn": compute_original_classaware_reliability(
                X_train_scaled,
                y_train,
                X_val_scaled,
                preds,
                k=10,
                postprocess=True,
            ),
            "hash_classaware_knn": compute_hash_classaware_reliability(
                X_train_scaled,
                y_train,
                X_val_scaled,
                preds,
                k=10,
                postprocess=True,
            ),
            "hash_classaware_knn_no_postprocess": compute_hash_classaware_reliability(
                X_train_scaled,
                y_train,
                X_val_scaled,
                preds,
                k=10,
                postprocess=False,
            ),
            "original_feature_density_knn": compute_classagnostic_density_reliability(
                X_train_scaled,
                X_val_scaled,
                k=10,
                postprocess=True,
            ),
            "hash_density_knn": compute_hash_density_reliability(
                X_train_scaled,
                X_val_scaled,
                k=10,
                postprocess=True,
            ),
        }

        all_errors.append(errors)
        for name, values in scores.items():
            score_store[name]["scores"].append(np.asarray(values, dtype=np.float32))

        client_summaries.append(
            {
                "client_id": int(client["client_id"]),
                "client": client["name"],
                "n_eval": int(len(y_val)),
                "n_errors": int(errors.sum()),
                "error_rate": float(errors.mean()),
                "local_temperature": float(temperature),
            }
        )
        print(
            f"Client {client['client_id']} | {client['name']} | "
            f"eval={len(y_val)} | errors={errors.sum()} | T={temperature:.3f}"
        )

    errors_all = np.concatenate(all_errors)
    rows = []
    for name, item in score_store.items():
        scores_all = np.concatenate(item["scores"])
        metrics = detection_metrics(
            errors_all,
            scores_all,
            higher_is_more_reliable=item["higher_is_more_reliable"],
        )
        if item["higher_is_more_reliable"]:
            risk5 = risk_at_k(errors_all, scores_all, 0.05)
            risk10 = risk_at_k(errors_all, scores_all, 0.10)
        else:
            # Convert uncertainty to reliability only for risk-at-k selection.
            risk5 = risk_at_k(errors_all, -scores_all, 0.05)
            risk10 = risk_at_k(errors_all, -scores_all, 0.10)
        rows.append(
            {
                "method": name,
                "family": item["family"],
                "fl_compatible": True,
                "higher_is_more_reliable": bool(item["higher_is_more_reliable"]),
                "AUROC": metrics["AUROC"],
                "AUPRC": metrics["AUPRC"],
                "Risk@5%": risk5,
                "Risk@10%": risk10,
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        ["AUROC", "AUPRC"],
        ascending=False,
    )

    summary = {
        "n_samples": int(len(errors_all)),
        "n_errors": int(errors_all.sum()),
        "error_rate": float(errors_all.mean()),
        "k": 10,
        "hash_dim": HASH_DIM,
        "hash_seed": HASH_SEED,
        "dataset": dataset_spec.dataset,
        "partition": dataset_spec.partition,
        "feature_column": dataset_spec.feature_column,
        "scenario": dataset_spec.suffix,
        "seed": args.seed,
        "label_skew_alpha": args.label_skew_alpha,
        "clients": client_summaries,
        "methods": results_df.to_dict(orient="records"),
    }
    return {"summary": summary, "results": results_df}


if __name__ == "__main__":
    args = parse_args()
    output_dir = PROJECT_ROOT / "artifacts" / "outputs"
    results_dir = PROJECT_ROOT / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    evaluated = evaluate(args)
    results_df = evaluated["results"]
    summary = evaluated["summary"]

    scenario = summary["scenario"]
    output_suffix = scenario if args.seed == 42 else f"{scenario}_seed{args.seed}"
    csv_path = output_dir / f"baseline_error_detection_metrics_{output_suffix}.csv"
    table_path = results_dir / f"baseline_error_detection_comparison_{output_suffix}.csv"
    json_path = output_dir / f"baseline_error_detection_metrics_{output_suffix}.json"

    results_df.to_csv(csv_path, index=False)
    results_df.to_csv(table_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[Baseline Error Detection Comparison]")
    print(results_df.to_string(index=False))
    print("\nSummary:")
    print(
        json.dumps(
            {
                "n_samples": summary["n_samples"],
                "n_errors": summary["n_errors"],
                "error_rate": summary["error_rate"],
            },
            indent=2,
        )
    )
    print(f"\nSaved JSON : {json_path}")
    print(f"Saved CSV  : {csv_path}")
    print(f"Saved Table: {table_path}")
