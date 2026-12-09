import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"
_lock = threading.Lock()


class Metrics:
    def __init__(self):
        self.total = 0                       # counter: all predictions
        self.errors = 0                      # counter: errors
        self.recent_flags = deque(maxlen=100)  # gauge: last 100 cancel-risk flags
        self.latencies = []                  # distribution of latency in ms

    def record(self, latency_ms, error=False):
        with _lock:
            self.total += 1
            self.errors += int(error)
            self.latencies.append(float(latency_ms))

    def record_flag(self, flag):
        with _lock:
            self.recent_flags.append(int(flag))

    def flagged_share(self):
        return sum(self.recent_flags) / len(self.recent_flags) if self.recent_flags else 0.0

    def percentiles(self):
        if not self.latencies:
            return {}
        a = np.array(self.latencies)
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99)), "mean": float(a.mean())}

    def reset(self):
        self.__init__()


metrics = Metrics()


def log_prediction(model_version, endpoint, prediction, confidence, latency_ms):
    """One JSON line per request. Never the request body, personal data or keys."""
    os.makedirs("logs", exist_ok=True)
    line = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 3),
    }
    with _lock, open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")