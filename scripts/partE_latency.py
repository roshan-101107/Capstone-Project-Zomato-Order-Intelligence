import os

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH, metrics
from src.report import md_table
from tests.api_checks import FIELDS, payload

os.makedirs("logs", exist_ok=True)
if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)
rows = pd.read_csv("data/test.csv").dropna(subset=FIELDS).head(100).reset_index(drop=True)

with TestClient(app) as client:
    metrics.reset()
    for i in range(200):
        p = payload(rows.iloc[i % len(rows)])
        client.post("/predict/eta" if i % 2 == 0 else "/predict/cancel-risk", json=p)

pct = metrics.percentiles()
print("requests:", metrics.total, "| errors:", metrics.errors)
print("latency ms: P50 %.2f | P95 %.2f | P99 %.2f | mean %.2f" % (pct["p50"], pct["p95"], pct["p99"], pct["mean"]))
print("share of the last 100 cancel-risk predictions that were flagged: %.2f" % metrics.flagged_share())

lines = open(LOG_PATH, encoding="utf-8").read().splitlines()
assert len(lines) == 200
sample = lines[:20]
print("\n20 sample log lines:")
print("\n".join(sample))
assert not any(k in l for l in sample for k in ["restaurant_id", "order_ts", "city", "order_value", "distance_km"])

table = pd.DataFrame([{"P50 ms": round(pct["p50"], 2), "P95 ms": round(pct["p95"], 2), "P99 ms": round(pct["p99"], 2)}])
with open("reports/partE_a_latency.md", "w", encoding="utf-8") as f:
    f.write("## Latency from 200 simulated requests (test client)\n\n" + md_table(table) + "\n\n")
    f.write(f"Counter: {metrics.total} predictions, {metrics.errors} errors. Gauge: {metrics.flagged_share():.2f} of the last 100 cancel-risk predictions were flagged.\n\n")
    f.write("20 sample log lines (no request bodies or personal data):\n\n```\n" + "\n".join(sample) + "\n```\n")
print("wrote reports/partE_a_latency.md")