## Latency from 200 simulated requests (test client)

| P50 ms | P95 ms | P99 ms |
|---|---|---|
| 13.4 | 17.51 | 24.44 |

Counter: 200 predictions, 0 errors. Gauge: 0.24 of the last 100 cancel-risk predictions were flagged.

20 sample log lines (no request bodies or personal data):

```
{"timestamp": "2026-12-09T07:22:47.703837+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 50.21, "confidence": 0.8, "latency_ms": 14.987}
{"timestamp": "2026-12-09T07:22:47.733031+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6841, "latency_ms": 22.601}
{"timestamp": "2026-12-09T07:22:47.752022+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 57.517, "confidence": 0.8, "latency_ms": 13.677}
{"timestamp": "2026-12-09T07:22:47.771310+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9706, "latency_ms": 13.98}
{"timestamp": "2026-12-09T07:22:47.791928+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 58.013, "confidence": 0.8, "latency_ms": 16.169}
{"timestamp": "2026-12-09T07:22:47.811962+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9094, "latency_ms": 12.853}
{"timestamp": "2026-12-09T07:22:47.828687+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 78.086, "confidence": 0.8, "latency_ms": 11.517}
{"timestamp": "2026-12-09T07:22:47.844299+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6057, "latency_ms": 10.729}
{"timestamp": "2026-12-09T07:22:47.864319+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 59.089, "confidence": 0.8, "latency_ms": 14.414}
{"timestamp": "2026-12-09T07:22:47.881606+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7411, "latency_ms": 11.896}
{"timestamp": "2026-12-09T07:22:47.896896+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 60.191, "confidence": 0.8, "latency_ms": 10.609}
{"timestamp": "2026-12-09T07:22:47.916732+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8933, "latency_ms": 15.135}
{"timestamp": "2026-12-09T07:22:47.931508+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.859, "confidence": 0.8, "latency_ms": 10.852}
{"timestamp": "2026-12-09T07:22:47.949724+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8369, "latency_ms": 12.288}
{"timestamp": "2026-12-09T07:22:47.966169+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 43.308, "confidence": 0.8, "latency_ms": 11.733}
{"timestamp": "2026-12-09T07:22:47.983455+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5358, "latency_ms": 12.622}
{"timestamp": "2026-12-09T07:22:47.999822+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 41.463, "confidence": 0.8, "latency_ms": 11.496}
{"timestamp": "2026-12-09T07:22:48.018329+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6653, "latency_ms": 14.118}
{"timestamp": "2026-12-09T07:22:48.035326+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.731, "confidence": 0.8, "latency_ms": 11.972}
{"timestamp": "2026-12-09T07:22:48.052777+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6312, "latency_ms": 12.287}
```
