## 5b. Second guardrail tried: cross-encoder relevance check

After testing the assistant, a second guard was tried: after the dense guard (threshold 0.25), a cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) scores the question against the top policy and the assistant refuses below a cutoff. Dense guard alone: answers 16/16 golden questions and refuses 4/8 out-of-scope questions (combined 0.8333). Best cross-encoder cutoff -5.5: answers 10/16, refuses 7/8 (combined 0.7083). The second guard is NOT adopted: it refuses real customer questions, so the combined rate is lower than with the dense guard alone. Both rates were measured on the same questions the thresholds were chosen on, so they are optimistic.

| cross_encoder_cutoff | golden_answered | oos_refused | combined |
|---|---|---|---|
| -10.0 | 12.0 | 4.0 | 0.6667 |
| -9.0 | 11.0 | 5.0 | 0.6667 |
| -8.5 | 11.0 | 5.0 | 0.6667 |
| -8.0 | 11.0 | 5.0 | 0.6667 |
| -7.5 | 11.0 | 5.0 | 0.6667 |
| -7.0 | 11.0 | 5.0 | 0.6667 |
| -6.0 | 10.0 | 6.0 | 0.6667 |
| -5.5 | 10.0 | 7.0 | 0.7083 |
| -5.0 | 9.0 | 7.0 | 0.6667 |
| -4.5 | 9.0 | 7.0 | 0.6667 |
| -4.0 | 9.0 | 7.0 | 0.6667 |
| -3.5 | 9.0 | 7.0 | 0.6667 |
| -3.0 | 9.0 | 7.0 | 0.6667 |
