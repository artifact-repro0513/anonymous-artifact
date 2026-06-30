from __future__ import annotations

from pathlib import Path
import argparse
import copy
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
    Scenario,
    SurrogateMLP,
    build_protocols,
    detection_metrics,
    ensure_dirs,
    predict_surrogate,
    regression_metrics,
    set_seed,
)
from federated.reliability import compute_hash_classaware_reliability  # noqa: E402

REPRESENTATIVE = [
    Scenario("native", "native", "native", None),
    Scenario("chuc_iid", "chuc", "iid", None),
    Scenario("support2_iid", "support2", "iid", None),
    Scenario("support2_label_skew", "support2", "label_skew", None),
]
SEEDS = [42, 43, 44]
DEFAULTS = {"n_hash": 128, "k": 10}
VARIANTS = [
    ("n_hash", 64),
    ("n_hash", 128),
    ("n_hash", 256),
    ("k", 5),
    ("k", 10),
    ("k", 20),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICSE hash/neighborhood sensitivity study.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scenario", choices=[s.scenario for s in REPRESENTATIVE], default=None)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--local-epochs", type=int, default=2)
    return parser.parse_args()


def local_train(model, X, y, local_epochs, device):
    local = copy.deepcopy(model).to(device)
    opt = torch.optim.Adam(local.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    ds = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    loader = torch.utils.data.DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)
    for _ in range(local_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(local(xb), yb)
            loss.backward()
            opt.step()
    return local.state_dict(), len(X)


def train_fedavg(local_data, seed, rounds, local_epochs, device):
    set_seed(seed)
    model = SurrogateMLP(local_data[0]["X_train"].shape[1]).to(device)
    for _ in range(rounds):
        states, weights = [], []
        for data in local_data:
            state, weight = local_train(model, data["X_train"], data["R_train"], local_epochs, device)
            states.append(state)
            weights.append(weight)
        total = float(sum(weights))
        avg = copy.deepcopy(states[0])
        for key in avg:
            avg[key] = sum(state[key] * (weight / total) for state, weight in zip(states, weights))
        model.load_state_dict(avg)
    return model


def evaluate_variant(scenario: Scenario, seed: int, parameter_name: str, parameter_value: int, args, device: str) -> dict:
    params = dict(DEFAULTS)
    params[parameter_name] = parameter_value
    protocols, _ = build_protocols(scenario, seed)
    local_data = []
    errors_all, teacher_all, X_eval_all = [], [], []
    for p in protocols:
        teacher = compute_hash_classaware_reliability(
            X_train_scaled=p["X_base_scaled"],
            y_train=p["y_base"],
            X_query_scaled=p["X_eval_scaled"],
            query_pred=p["preds"],
            k=params["k"],
            n_hash=params["n_hash"],
            postprocess=True,
        ).astype(np.float32)
        local_data.append(
            {
                "X_train": p["X_eval_scaled"][p["sur_train_idx"]],
                "R_train": teacher[p["sur_train_idx"]],
                "X_eval": p["X_eval_scaled"][p["sur_eval_idx"]],
            }
        )
        errors_all.append(p["errors"][p["sur_eval_idx"]])
        teacher_all.append(teacher[p["sur_eval_idx"]])
        X_eval_all.append(p["X_eval_scaled"][p["sur_eval_idx"]])
    errors = np.concatenate(errors_all)
    teacher_scores = np.concatenate(teacher_all)
    X_eval = np.vstack(X_eval_all).astype(np.float32)
    model = train_fedavg(local_data, seed, args.rounds, args.local_epochs, device)
    surrogate = predict_surrogate(model, X_eval, device=device)
    teacher_m = detection_metrics(errors, teacher_scores)
    surrogate_m = detection_metrics(errors, surrogate)
    reg = regression_metrics(teacher_scores, surrogate)
    return {
        "scenario": scenario.scenario,
        "dataset": scenario.dataset,
        "partition": scenario.partition,
        "feature_column": scenario.feature_column or "",
        "seed": seed,
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "teacher_auroc": teacher_m["auroc"],
        "surrogate_auroc": surrogate_m["auroc"],
        "surrogate_r2": reg["r2"],
        "pearson_to_teacher": reg["pearson"],
        "spearman_to_teacher": reg["spearman"],
        "risk_at_5": surrogate_m["risk_at_5"],
    }


def main() -> None:
    args = parse_args()
    _, table_dir, _ = ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [args.seed] if args.seed is not None else SEEDS
    scenarios = [s for s in REPRESENTATIVE if args.scenario is None or s.scenario == args.scenario]
    rows = []
    for scenario in scenarios:
        for seed in seeds:
            for name, value in VARIANTS:
                print(f"Hash sensitivity: {scenario.scenario} seed={seed} {name}={value}")
                rows.append(evaluate_variant(scenario, seed, name, value, args, device))
    out = table_dir / "icse_hash_parameter_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved hash parameter sensitivity table: {out}")


if __name__ == "__main__":
    main()

