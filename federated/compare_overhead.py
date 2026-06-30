from pathlib import Path
import json
import pandas as pd


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    project_root = Path(__file__).resolve().parent.parent
    base_dir = project_root / "results" / "tables" / "overhead"

    without_surrogate = load_json(base_dir / "without_surrogate_overhead.json")["summary"]
    teacher_stage = load_json(base_dir / "teacher_reliability_overhead.json")
    dataset_stage = load_json(base_dir / "surrogate_dataset_overhead.json")
    surrogate_train = load_json(base_dir / "surrogate_training_overhead.json")["summary"]

    without_total_compute = without_surrogate["total_compute_time_sec"]
    without_total_upload = without_surrogate["total_upload_bytes"]
    without_total_download = without_surrogate["total_download_bytes"]
    without_total_comm = without_surrogate["total_comm_bytes"]

    with_total_compute = (
        without_surrogate["total_compute_time_sec"]
        + teacher_stage["compute_time_sec"]
        + dataset_stage["compute_time_sec"]
        + surrogate_train["total_compute_time_sec"]
    )

    with_total_upload = (
        without_surrogate["total_upload_bytes"]
        + teacher_stage["upload_bytes"]
        + dataset_stage["upload_bytes"]
        + surrogate_train["total_upload_bytes"]
    )

    with_total_download = (
        without_surrogate["total_download_bytes"]
        + teacher_stage["download_bytes"]
        + dataset_stage["download_bytes"]
        + surrogate_train["total_download_bytes"]
    )

    with_total_comm = with_total_upload + with_total_download

    rows = [
        {
            "setting": "without_surrogate",
            "total_compute_time_sec": without_total_compute,
            "total_upload_mb": without_total_upload / (1024.0 * 1024.0),
            "total_download_mb": without_total_download / (1024.0 * 1024.0),
            "total_comm_mb": without_total_comm / (1024.0 * 1024.0),
        },
        {
            "setting": "with_surrogate",
            "total_compute_time_sec": with_total_compute,
            "total_upload_mb": with_total_upload / (1024.0 * 1024.0),
            "total_download_mb": with_total_download / (1024.0 * 1024.0),
            "total_comm_mb": with_total_comm / (1024.0 * 1024.0),
        },
        {
            "setting": "extra_overhead",
            "total_compute_time_sec": with_total_compute - without_total_compute,
            "total_upload_mb": (with_total_upload - without_total_upload) / (1024.0 * 1024.0),
            "total_download_mb": (with_total_download - without_total_download) / (1024.0 * 1024.0),
            "total_comm_mb": (with_total_comm - without_total_comm) / (1024.0 * 1024.0),
        }
    ]

    df = pd.DataFrame(rows)

    extra_compute_ratio = (
        (with_total_compute - without_total_compute) / without_total_compute * 100.0
        if without_total_compute > 0 else 0.0
    )
    extra_comm_ratio = (
        (with_total_comm - without_total_comm) / without_total_comm * 100.0
        if without_total_comm > 0 else 0.0
    )

    print("\n===== Overhead Comparison =====")
    print(df)
    print(f"\nExtra computation overhead: {extra_compute_ratio:.2f}%")
    print(f"Extra communication overhead: {extra_comm_ratio:.2f}%")

    out_csv = base_dir / "overhead_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved comparison table to: {out_csv}")


if __name__ == "__main__":
    main()