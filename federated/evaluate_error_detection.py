# from pathlib import Path
# import json
# import joblib
# import numpy as np
# import pandas as pd
#
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import roc_auc_score, average_precision_score
# from sklearn.neighbors import NearestNeighbors
#
#
# feature_cols = [
#     'patientGender', 'patientAge', 'glasgowScale', 'hematocrit',
#     'hemoglobin', 'leucocitos', 'lymphocytes', 'urea',
#     'creatinine', 'platelets', 'diuresis', 'SBP', 'DBP',
#     'glasgowScale_missing'
# ]
#
# label_col = "outcomeType"
#
#
# def load_clients():
#     project_root = Path(__file__).resolve().parent.parent
#     data_dir = project_root / "data" / "federated"
#     files = sorted(data_dir.glob("*.csv"))
#
#     clients = []
#     for cid, f in enumerate(files):
#         df = pd.read_csv(f)
#         X = df[feature_cols].values
#         y = df[label_col].values
#         clients.append({
#             "client_id": cid,
#             "name": f.stem,
#             "X": X,
#             "y": y
#         })
#     return clients
#
#
# def train_and_split(X, y):
#     X_train, X_val, y_train, y_val = train_test_split(
#         X, y,
#         test_size=0.2,
#         stratify=y,
#         random_state=42
#     )
#
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_val_scaled = scaler.transform(X_val)
#
#     model = LogisticRegression(
#         max_iter=5000,
#         class_weight="balanced",
#         solver="lbfgs"
#     )
#     model.fit(X_train_scaled, y_train)
#
#     return model, scaler, X_train_scaled, X_val_scaled, y_train, y_val
#
#
# def compute_classaware_reliability(
#     X_train_scaled,
#     y_train,
#     X_val_scaled,
#     val_pred,
#     k=10
# ):
#     reliabilities = []
#
#     for i in range(len(X_val_scaled)):
#         x = X_val_scaled[i].reshape(1, -1)
#         pred_class = val_pred[i]
#
#         same_mask = (y_train == pred_class)
#         other_mask = (y_train != pred_class)
#
#         X_same = X_train_scaled[same_mask]
#         X_other = X_train_scaled[other_mask]
#
#         k_same = min(k, len(X_same))
#         k_other = min(k, len(X_other))
#
#         if k_same == 0 or k_other == 0:
#             reliabilities.append(0.5)
#             continue
#
#         nn_same = NearestNeighbors(n_neighbors=k_same)
#         nn_same.fit(X_same)
#         d_same, _ = nn_same.kneighbors(x)
#         d_same = d_same.mean()
#
#         nn_other = NearestNeighbors(n_neighbors=k_other)
#         nn_other.fit(X_other)
#         d_other, _ = nn_other.kneighbors(x)
#         d_other = d_other.mean()
#
#         score = d_other / (d_same + d_other + 1e-8)
#         reliabilities.append(score)
#
#     return np.array(reliabilities)
#
#
# def error_detection_metrics(error_labels, reliability_scores):
#     # reliability 越高，越不容易错
#     # 所以转成 error score 时取负号
#     error_scores = -reliability_scores
#
#     auroc = roc_auc_score(error_labels, error_scores)
#     auprc = average_precision_score(error_labels, error_scores)
#
#     return {
#         "AUROC": float(auroc),
#         "AUPRC": float(auprc)
#     }
#
#
# if __name__ == "__main__":
#     project_root = Path(__file__).resolve().parent.parent
#     surrogate_path = project_root / "artifacts" / "models" / "surrogate_model_hgbr_classaware.joblib"
#     output_dir = project_root / "artifacts" / "outputs"
#     results_dir = project_root / "results" / "tables"
#
#     output_dir.mkdir(parents=True, exist_ok=True)
#     results_dir.mkdir(parents=True, exist_ok=True)
#
#     surrogate_model = joblib.load(surrogate_path)
#     clients = load_clients()
#
#     all_errors = []
#     all_pmax = []
#     all_teacher = []
#     all_surrogate = []
#
#     print("Evaluating error detection (class-aware teacher)")
#     print("=" * 60)
#
#     for c in clients:
#         model, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(c["X"], c["y"])
#
#         probs = model.predict_proba(X_val_scaled)
#         preds = model.predict(X_val_scaled)
#
#         p_max = probs.max(axis=1)
#
#         teacher_reliability = compute_classaware_reliability(
#             X_train_scaled=X_train_scaled,
#             y_train=y_train,
#             X_val_scaled=X_val_scaled,
#             val_pred=preds,
#             k=10
#         )
#
#         surrogate_reliability = surrogate_model.predict(X_val_scaled)
#
#         errors = (preds != y_val).astype(int)
#
#         all_errors.append(errors)
#         all_pmax.append(p_max)
#         all_teacher.append(teacher_reliability)
#         all_surrogate.append(surrogate_reliability)
#
#         print(
#             f"Client {c['client_id']} | {c['name']} | "
#             f"val={len(y_val)} | errors={errors.sum()}"
#         )
#
#     all_errors = np.concatenate(all_errors)
#     all_pmax = np.concatenate(all_pmax)
#     all_teacher = np.concatenate(all_teacher)
#     all_surrogate = np.concatenate(all_surrogate)
#
#     metrics = {
#         "p_max": error_detection_metrics(all_errors, all_pmax),
#         "teacher_reliability": error_detection_metrics(all_errors, all_teacher),
#         "surrogate_reliability": error_detection_metrics(all_errors, all_surrogate),
#         "summary": {
#             "n_samples": int(len(all_errors)),
#             "n_errors": int(all_errors.sum()),
#             "error_rate": float(all_errors.mean())
#         }
#     }
#
#     df = pd.DataFrame([
#         {
#             "method": "p_max",
#             "AUROC": metrics["p_max"]["AUROC"],
#             "AUPRC": metrics["p_max"]["AUPRC"]
#         },
#         {
#             "method": "teacher_reliability",
#             "AUROC": metrics["teacher_reliability"]["AUROC"],
#             "AUPRC": metrics["teacher_reliability"]["AUPRC"]
#         },
#         {
#             "method": "surrogate_reliability",
#             "AUROC": metrics["surrogate_reliability"]["AUROC"],
#             "AUPRC": metrics["surrogate_reliability"]["AUPRC"]
#         }
#     ])
#
#     json_path = output_dir / "error_detection_metrics_classaware.json"
#     csv_path = output_dir / "error_detection_metrics_classaware.csv"
#     table_path = results_dir / "federated_error_detection_comparison_classaware.csv"
#
#     with open(json_path, "w", encoding="utf-8") as f:
#         json.dump(metrics, f, indent=2)
#
#     df.to_csv(csv_path, index=False)
#     df.to_csv(table_path, index=False)
#
#     print("\n[Error Detection Comparison]")
#     print(df.to_string(index=False))
#
#     print("\nSummary:")
#     print(json.dumps(metrics["summary"], indent=2))
#
#     print(f"\nSaved JSON : {json_path}")
#     print(f"Saved CSV  : {csv_path}")
#     print(f"Saved Table: {table_path}")


from pathlib import Path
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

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


feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit',
    'hemoglobin', 'leucocitos', 'lymphocytes', 'urea',
    'creatinine', 'platelets', 'diuresis', 'SBP', 'DBP',
    'glasgowScale_missing'
]

label_col = "outcomeType"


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


def load_clients():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "federated"
    files = sorted(data_dir.glob("*.csv"))

    clients = []
    for cid, f in enumerate(files):
        df = pd.read_csv(f)
        X = df[feature_cols].values.astype(np.float32)
        y = df[label_col].values.astype(np.int64)
        clients.append({
            "client_id": cid,
            "name": f.stem,
            "X": X,
            "y": y
        })
    return clients


def train_and_split(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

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


def error_detection_metrics(error_labels, reliability_scores):
    error_scores = -reliability_scores

    auroc = roc_auc_score(error_labels, error_scores)
    auprc = average_precision_score(error_labels, error_scores)

    return {
        "AUROC": float(auroc),
        "AUPRC": float(auprc)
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

def plot_error_rejection_curve(errors, score_dict, save_path):
    """
    errors: 1 means wrong prediction, 0 means correct
    score_dict: {name: reliability_scores}
    reliability越低越不可靠，所以先按从低到高排序，再逐步移除
    """
    if plt is None:
        print("matplotlib is not installed; skip error rejection curve.")
        return

    plt.figure(figsize=(7, 5))

    n = len(errors)
    remove_fracs = np.linspace(0.0, 0.5, 51)  # 从0%移除到50%

    for name, scores in score_dict.items():
        order = np.argsort(scores)  # reliability低的排前面
        curve = []

        for frac in remove_fracs:
            n_remove = int(frac * n)
            kept_idx = order[n_remove:]

            if len(kept_idx) == 0:
                curve.append(np.nan)
            else:
                curve.append(errors[kept_idx].mean())

        plt.plot(remove_fracs * 100, curve, label=name)

    plt.xlabel("Removed lowest-reliability samples (%)")
    plt.ylabel("Error rate of remaining samples")
    plt.title("Error Rejection Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_reliability_distribution(reliability_scores, errors, save_path, title):
    """
    画 correct vs incorrect 的 reliability 分布
    """
    if plt is None:
        print("matplotlib is not installed; skip reliability distribution plot.")
        return

    plt.figure(figsize=(7, 5))

    correct_scores = reliability_scores[errors == 0]
    wrong_scores = reliability_scores[errors == 1]

    bins = 40
    plt.hist(correct_scores, bins=bins, alpha=0.6, density=True, label="Correct")
    plt.hist(wrong_scores, bins=bins, alpha=0.6, density=True, label="Incorrect")

    plt.xlabel("Reliability score")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()



if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    surrogate_path = project_root / "artifacts" / "models" / "surrogate_model_mlp_classaware.pt"
    output_dir = project_root / "artifacts" / "outputs"
    results_dir = project_root / "results" / "tables"
    figures_dir = project_root / "results" / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    surrogate_model = load_surrogate_model(surrogate_path, device=device)
    clients = load_clients()

    all_errors = []
    all_pmax = []
    all_teacher = []
    all_surrogate = []

    print("Evaluating error detection (hash-based class-aware teacher + MLP surrogate)")
    print("=" * 60)

    for c in clients:
        model, scaler, X_train_scaled, X_val_scaled, y_train, y_val = train_and_split(c["X"], c["y"])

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

        surrogate_reliability = predict_surrogate(
            surrogate_model,
            X_val_scaled,
            device=device
        )

        errors = (preds != y_val).astype(int)

        all_errors.append(errors)
        all_pmax.append(p_max)
        all_teacher.append(teacher_reliability)
        all_surrogate.append(surrogate_reliability)

        print(
            f"Client {c['client_id']} | {c['name']} | "
            f"val={len(y_val)} | errors={errors.sum()}"
        )

    all_errors = np.concatenate(all_errors)
    all_pmax = np.concatenate(all_pmax)
    all_teacher = np.concatenate(all_teacher)
    all_surrogate = np.concatenate(all_surrogate)

    plot_error_rejection_curve(
        errors=all_errors,
        score_dict={
            "p_max": all_pmax,
            "teacher": all_teacher,
            "surrogate": all_surrogate
        },
        save_path=figures_dir / "error_rejection_curve_mlp_classaware.png"
    )

    plot_reliability_distribution(
        reliability_scores=all_surrogate,
        errors=all_errors,
        save_path=figures_dir / "reliability_distribution_surrogate_mlp_classaware.png",
        title="Reliability Distribution (Surrogate)"
    )

    plot_reliability_distribution(
        reliability_scores=all_teacher,
        errors=all_errors,
        save_path=figures_dir / "reliability_distribution_teacher_mlp_classaware.png",
        title="Reliability Distribution (Teacher)"
    )



    metrics = {
        "p_max": error_detection_metrics(all_errors, all_pmax),
        "teacher_reliability": error_detection_metrics(all_errors, all_teacher),
        "surrogate_reliability": error_detection_metrics(all_errors, all_surrogate),
        "summary": {
            "n_samples": int(len(all_errors)),
            "n_errors": int(all_errors.sum()),
            "error_rate": float(all_errors.mean())
        }
    }

    df = pd.DataFrame([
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
            "method": "surrogate_reliability",
            "AUROC": metrics["surrogate_reliability"]["AUROC"],
            "AUPRC": metrics["surrogate_reliability"]["AUPRC"]
        }
    ])

    json_path = output_dir / "error_detection_metrics_mlp_classaware.json"
    csv_path = output_dir / "error_detection_metrics_mlp_classaware.csv"
    table_path = results_dir / "federated_error_detection_comparison_mlp_classaware.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    df.to_csv(csv_path, index=False)
    df.to_csv(table_path, index=False)

    print("\n[Error Detection Comparison]")
    print(df.to_string(index=False))

    print("\nSummary:")
    print(json.dumps(metrics["summary"], indent=2))

    print(f"\nSaved JSON : {json_path}")
    print(f"Saved CSV  : {csv_path}")
    print(f"Saved Table: {table_path}")
