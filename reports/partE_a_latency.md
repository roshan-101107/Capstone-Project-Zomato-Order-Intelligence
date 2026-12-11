## Latency from 200 simulated requests (test client)

| P50 ms | P95 ms | P99 ms |
|---|---|---|
| 12.19 | 16.3 | 18.05 |

Counter: 200 predictions, 0 errors. Gauge: 0.24 of the last 100 cancel-risk predictions were flagged.

20 sample log lines (no request bodies or personal data):

```
{"timestamp": "2026-12-11T15:40:05.607989+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 50.21, "confidence": 0.8, "latency_ms": 11.565}
{"timestamp": "2026-12-11T15:40:05.627934+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6841, "latency_ms": 14.962}
{"timestamp": "2026-12-11T15:40:05.643932+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 57.517, "confidence": 0.8, "latency_ms": 11.767}
{"timestamp": "2026-12-11T15:40:05.660934+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9706, "latency_ms": 12.703}
{"timestamp": "2026-12-11T15:40:05.678933+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 58.013, "confidence": 0.8, "latency_ms": 11.703}
{"timestamp": "2026-12-11T15:40:05.694936+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9094, "latency_ms": 12.298}
{"timestamp": "2026-12-11T15:40:05.710933+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 78.086, "confidence": 0.8, "latency_ms": 11.266}
{"timestamp": "2026-12-11T15:40:05.727935+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6057, "latency_ms": 12.202}
{"timestamp": "2026-12-11T15:40:05.743936+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 59.089, "confidence": 0.8, "latency_ms": 11.554}
{"timestamp": "2026-12-11T15:40:05.760933+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7411, "latency_ms": 12.131}
{"timestamp": "2026-12-11T15:40:05.776932+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 60.191, "confidence": 0.8, "latency_ms": 11.921}
{"timestamp": "2026-12-11T15:40:05.796933+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8933, "latency_ms": 14.225}
{"timestamp": "2026-12-11T15:40:05.811933+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.859, "confidence": 0.8, "latency_ms": 11.005}
{"timestamp": "2026-12-11T15:40:05.831933+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8369, "latency_ms": 15.589}
{"timestamp": "2026-12-11T15:40:05.847937+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 43.308, "confidence": 0.8, "latency_ms": 11.236}
{"timestamp": "2026-12-11T15:40:05.864933+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5358, "latency_ms": 12.842}
{"timestamp": "2026-12-11T15:40:05.881933+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 41.463, "confidence": 0.8, "latency_ms": 12.243}
{"timestamp": "2026-12-11T15:40:05.899933+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6653, "latency_ms": 12.831}
{"timestamp": "2026-12-11T15:40:05.914933+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.731, "confidence": 0.8, "latency_ms": 11.04}
{"timestamp": "2026-12-11T15:40:05.931661+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6312, "latency_ms": 12.774}
```
