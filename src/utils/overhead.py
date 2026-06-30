from pathlib import Path
import json
import time
from typing import Dict, Any, Optional

import pandas as pd
import torch


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def bytes_to_mb(num_bytes: float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def get_tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def get_state_dict_nbytes(state_dict: Dict[str, torch.Tensor]) -> int:
    total = 0
    for _, v in state_dict.items():
        if torch.is_tensor(v):
            total += get_tensor_nbytes(v)
    return int(total)


def get_model_nbytes(model: torch.nn.Module) -> int:
    return get_state_dict_nbytes(model.state_dict())


class StageTimer:
    def __init__(self):
        self._starts = {}

    def start(self, name: str):
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        if name not in self._starts:
            raise ValueError(f"Timer '{name}' was not started.")
        elapsed = time.perf_counter() - self._starts[name]
        del self._starts[name]
        return float(elapsed)


class OverheadTracker:
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.total_compute_time_sec = 0.0
        self.total_upload_bytes = 0
        self.total_download_bytes = 0
        self.stage_times: Dict[str, float] = {}
        self.round_logs = []
        self.extra_info: Dict[str, Any] = {}

    def add_stage_time(self, stage_name: str, seconds: float):
        seconds = float(seconds)
        self.stage_times[stage_name] = self.stage_times.get(stage_name, 0.0) + seconds
        self.total_compute_time_sec += seconds

    def add_upload(self, num_bytes: int):
        self.total_upload_bytes += int(num_bytes)

    def add_download(self, num_bytes: int):
        self.total_download_bytes += int(num_bytes)

    def log_round(
        self,
        round_idx: int,
        compute_time_sec: float,
        upload_bytes: int,
        download_bytes: int,
        extra: Optional[Dict[str, Any]] = None,
    ):
        compute_time_sec = float(compute_time_sec)
        upload_bytes = int(upload_bytes)
        download_bytes = int(download_bytes)

        self.round_logs.append({
            "round": int(round_idx),
            "compute_time_sec": compute_time_sec,
            "upload_bytes": upload_bytes,
            "download_bytes": download_bytes,
            "total_comm_bytes": upload_bytes + download_bytes,
            **(extra or {})
        })

        self.total_compute_time_sec += compute_time_sec
        self.total_upload_bytes += upload_bytes
        self.total_download_bytes += download_bytes

    def set_extra_info(self, key: str, value: Any):
        self.extra_info[key] = value

    def summary(self) -> Dict[str, Any]:
        total_comm_bytes = self.total_upload_bytes + self.total_download_bytes
        avg_round_time = (
            sum(x["compute_time_sec"] for x in self.round_logs) / len(self.round_logs)
            if len(self.round_logs) > 0 else 0.0
        )

        return {
            "experiment_name": self.experiment_name,
            "total_compute_time_sec": float(self.total_compute_time_sec),
            "total_upload_bytes": int(self.total_upload_bytes),
            "total_download_bytes": int(self.total_download_bytes),
            "total_comm_bytes": int(total_comm_bytes),
            "total_upload_mb": bytes_to_mb(self.total_upload_bytes),
            "total_download_mb": bytes_to_mb(self.total_download_bytes),
            "total_comm_mb": bytes_to_mb(total_comm_bytes),
            "avg_round_time_sec": float(avg_round_time),
            "stage_times": self.stage_times,
            "num_rounds": int(len(self.round_logs)),
            "extra_info": self.extra_info,
        }

    def save_json(self, output_path):
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        payload = {
            "summary": self.summary(),
            "round_logs": self.round_logs,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_round_csv(self, output_path):
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        df = pd.DataFrame(self.round_logs)
        df.to_csv(output_path, index=False)