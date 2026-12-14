## Latency from 200 simulated requests (test client)

| P50 ms | P95 ms | P99 ms |
|---|---|---|
| 11.8 | 16.27 | 19.15 |

Counter: 200 predictions, 0 errors. Gauge: 0.24 of the last 100 cancel-risk predictions were flagged.

20 sample log lines (no request bodies or personal data):

```
{"timestamp": "2026-12-14T06:36:54.472783+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 50.21, "confidence": 0.8, "latency_ms": 10.983}
{"timestamp": "2026-12-14T06:36:54.491784+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6841, "latency_ms": 14.357}
{"timestamp": "2026-12-14T06:36:54.507789+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 57.517, "confidence": 0.8, "latency_ms": 11.333}
{"timestamp": "2026-12-14T06:36:54.523789+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9706, "latency_ms": 12.194}
{"timestamp": "2026-12-14T06:36:54.540792+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 58.013, "confidence": 0.8, "latency_ms": 12.114}
{"timestamp": "2026-12-14T06:36:54.560791+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9094, "latency_ms": 15.12}
{"timestamp": "2026-12-14T06:36:54.575796+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 78.086, "confidence": 0.8, "latency_ms": 10.956}
{"timestamp": "2026-12-14T06:36:54.591797+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6057, "latency_ms": 12.03}
{"timestamp": "2026-12-14T06:36:54.606801+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 59.089, "confidence": 0.8, "latency_ms": 10.711}
{"timestamp": "2026-12-14T06:36:54.622797+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7411, "latency_ms": 11.696}
{"timestamp": "2026-12-14T06:36:54.637800+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 60.191, "confidence": 0.8, "latency_ms": 10.893}
{"timestamp": "2026-12-14T06:36:54.655800+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8933, "latency_ms": 13.481}
{"timestamp": "2026-12-14T06:36:54.670805+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.859, "confidence": 0.8, "latency_ms": 10.747}
{"timestamp": "2026-12-14T06:36:54.687804+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8369, "latency_ms": 12.113}
{"timestamp": "2026-12-14T06:36:54.702808+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 43.308, "confidence": 0.8, "latency_ms": 10.784}
{"timestamp": "2026-12-14T06:36:54.718810+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5358, "latency_ms": 12.023}
{"timestamp": "2026-12-14T06:36:54.737808+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 41.463, "confidence": 0.8, "latency_ms": 14.753}
{"timestamp": "2026-12-14T06:36:54.754814+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6653, "latency_ms": 11.772}
{"timestamp": "2026-12-14T06:36:54.769811+00:00", "model_version": "eta-4ba71099", "endpoint": "/predict/eta", "prediction": 61.731, "confidence": 0.8, "latency_ms": 10.936}
{"timestamp": "2026-12-14T06:36:54.785818+00:00", "model_version": "cancel-07bbdfc2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6312, "latency_ms": 11.728}
```
