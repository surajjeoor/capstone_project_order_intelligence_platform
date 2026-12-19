from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class MonitoringTracker:
    """In-memory monitoring metrics + structured JSONL prediction logger."""

    def __init__(self, log_path: Path = LOG_PATH):
        self.log_path = log_path
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def reset(self) -> None:
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_cancel_flags.clear()
        self.latencies_ms.clear()

    def record_error(self) -> None:
        self.total_errors += 1

    def log_prediction(
        self,
        *,
        model_version: str,
        endpoint: str,
        prediction: Any,
        confidence: float | None,
        latency_ms: float,
        flag: int | None = None,
    ) -> dict[str, Any]:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if endpoint == "/predict/cancel-risk" and flag is not None:
            self.recent_cancel_flags.append(int(flag))

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6) if confidence is not None else None,
            "latency_ms": round(float(latency_ms), 3),
        }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def cancel_flag_rate_last_100(self) -> float:
        if not self.recent_cancel_flags:
            return 0.0
        return float(sum(self.recent_cancel_flags) / len(self.recent_cancel_flags))

    def latency_quantiles_ms(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "mean": round(float(np.mean(arr)), 3),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_rate_last_100": round(self.cancel_flag_rate_last_100(), 4),
            "latency_ms": self.latency_quantiles_ms(),
        }


monitor = MonitoringTracker()