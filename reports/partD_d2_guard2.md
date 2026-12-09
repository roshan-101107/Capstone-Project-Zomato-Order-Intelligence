## 5b. Second guardrail: cross-encoder relevance check

Added after testing the assistant: the dense similarity cannot separate near-domain questions from real ones. After the dense guard (threshold 0.25), a cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) scores the question against the top policy, and the assistant refuses below a cutoff. The cutoff was chosen on the same 16 golden and 8 out-of-scope questions, so its scores are optimistic; chosen cutoff -5.5 (answers 10/16, refuses 7/8).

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
