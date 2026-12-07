## 3. Retrieval strategies (16 golden questions; rank of the expected document in the top 10, or miss)

Embedder: sentence-transformers all-MiniLM-L6-v2. BM25 tokens: re.findall('[a-z0-9]+') on the lower-cased '<doc_id>: <text>' string, positive scores only. Hybrid: reciprocal rank fusion with k = 60 over the top 10 of dense and BM25. Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2.

| question | expected | (a) dense | (b) BM25 | (c) hybrid RRF | (d) re-ranked |
|---|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 7 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| retriever | hit_rate_at_3 | MRR |
|---|---|---|
| (a) dense | 0.8125 | 0.8104 |
| (b) BM25 | 0.75 | 0.6224 |
| (c) hybrid RRF | 0.875 | 0.7763 |
| (d) re-ranked | 0.875 | 0.862 |

Best retriever by MRR (ties: hit rate at 3, then hybrid, re-ranked, dense, BM25): rerank.

## 4. Similarity-threshold guardrail sweep

If the top dense cosine similarity (1 - distance) is below the threshold, the assistant returns the fixed refusal sentence without generating. Out-of-scope questions are in data/oos_questions.json (4 near-domain, 4 far-domain).

| threshold | golden_answered | out_of_scope_refused | combined_correct |
|---|---|---|---|
| 0.25 | 16/16 (100%) | 4/8 (50%) | 0.8333 |
| 0.3 | 16/16 (100%) | 4/8 (50%) | 0.8333 |
| 0.35 | 13/16 (81%) | 4/8 (50%) | 0.7083 |
| 0.4 | 12/16 (75%) | 5/8 (62%) | 0.7083 |
| 0.45 | 11/16 (69%) | 8/8 (100%) | 0.7917 |
| 0.5 | 6/16 (38%) | 8/8 (100%) | 0.5833 |

Chosen threshold: 0.25 (highest combined rate; ties go to the lower threshold).
