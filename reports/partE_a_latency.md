## Latency from 200 simulated requests (test client)

| P50 ms | P95 ms | P99 ms |
|---|---|---|
| 11.91 | 17.12 | 19.78 |

Counter: 200 predictions, 0 errors. Gauge: 0.24 of the last 100 cancel-risk predictions were flagged.

20 sample log lines (no request bodies or personal data):

```
{"timestamp": "2026-12-14T14:08:33.991734+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 50.21, "confidence": 0.8, "latency_ms": 11.127}
{"timestamp": "2026-12-14T14:08:34.010731+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6841, "latency_ms": 14.561}
{"timestamp": "2026-12-14T14:08:34.026734+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 57.517, "confidence": 0.8, "latency_ms": 11.251}
{"timestamp": "2026-12-14T14:08:34.043734+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9706, "latency_ms": 12.595}
{"timestamp": "2026-12-14T14:08:34.060731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 58.013, "confidence": 0.8, "latency_ms": 12.109}
{"timestamp": "2026-12-14T14:08:34.079732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9094, "latency_ms": 14.52}
{"timestamp": "2026-12-14T14:08:34.098731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 78.086, "confidence": 0.8, "latency_ms": 14.42}
{"timestamp": "2026-12-14T14:08:34.119732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6057, "latency_ms": 16.143}
{"timestamp": "2026-12-14T14:08:34.134731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 59.089, "confidence": 0.8, "latency_ms": 10.788}
{"timestamp": "2026-12-14T14:08:34.150732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7411, "latency_ms": 11.786}
{"timestamp": "2026-12-14T14:08:34.165731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 60.191, "confidence": 0.8, "latency_ms": 10.766}
{"timestamp": "2026-12-14T14:08:34.181732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8933, "latency_ms": 12.097}
{"timestamp": "2026-12-14T14:08:34.197735+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.859, "confidence": 0.8, "latency_ms": 11.225}
{"timestamp": "2026-12-14T14:08:34.213731+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8369, "latency_ms": 11.999}
{"timestamp": "2026-12-14T14:08:34.229731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 43.308, "confidence": 0.8, "latency_ms": 12.163}
{"timestamp": "2026-12-14T14:08:34.247732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5358, "latency_ms": 11.874}
{"timestamp": "2026-12-14T14:08:34.263735+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 41.463, "confidence": 0.8, "latency_ms": 11.105}
{"timestamp": "2026-12-14T14:08:34.279731+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6653, "latency_ms": 11.937}
{"timestamp": "2026-12-14T14:08:34.294731+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.731, "confidence": 0.8, "latency_ms": 10.896}
{"timestamp": "2026-12-14T14:08:34.310955+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6312, "latency_ms": 11.842}
```
