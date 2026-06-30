from pathlib import Path
import pandas as pd

# feature 和 label
feature_cols = [
'patientGender','patientAge','glasgowScale','hematocrit',
'hemoglobin','leucocitos','lymphocytes','urea',
'creatinine','platelets','diuresis','SBP','DBP',
'glasgowScale_missing'
]

label_col = "outcomeType"


def load_clients():

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "federated"

    files = sorted(data_dir.glob("*.csv"))

    clients = []

    for cid, f in enumerate(files):

        df = pd.read_csv(f)

        X = df[feature_cols].values
        y = df[label_col].values

        clients.append({
            "client_id": cid,
            "name": f.stem,
            "X": X,
            "y": y
        })

    return clients


if __name__ == "__main__":

    clients = load_clients()

    print("Total clients:", len(clients))

    for c in clients:

        print(
            c["client_id"],
            c["name"],
            c["X"].shape,
            c["y"].shape
        )