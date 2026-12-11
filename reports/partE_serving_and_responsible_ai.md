# Part E: serving, MLOps and responsible AI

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


## Drift detection (reference: data/train.csv)

Two-sample Kolmogorov-Smirnov test and Population Stability Index (10 bins at the reference quantiles, duplicate edges dropped, 1e-4 for empty bins). PSI below 0.1: no drift; 0.1 to 0.2: monitor; above 0.2: significant drift. Missing values are ignored for numeric inputs; for weather, missing is its own category.

### (a) test.csv against the reference

| input | KS statistic | KS p-value | PSI | bins used | flag |
|---|---|---|---|---|---|
| items | 0.008 | 1 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.886 | 0.0017 | 10 | no drift |
| distance_km | 0.0142 | 0.847 | 0.0031 | 10 | no drift |
| prep_time_min (not a model feature) | 0.0144 | 0.832 | 0.003 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.008 | 1 | 0.0 | 1 | no drift |
| weather (clear, rain, heavy_rain, missing) | n/a | n/a | 0.0007 | 4 | no drift |

### (b) shifted copy of test.csv (distance_km + 4; 414 rows relabelled heavy_rain so that it makes up 25 percent, 598 of 2392 rows)

| input | KS statistic | KS p-value | PSI | bins used | flag |
|---|---|---|---|---|---|
| items | 0.008 | 1 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.886 | 0.0017 | 10 | no drift |
| distance_km | 0.6178 | 3.41e-321 | 4.8945 | 10 | significant drift |
| prep_time_min (not a model feature) | 0.0144 | 0.832 | 0.003 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.008 | 1 | 0.0 | 1 | no drift |
| weather (clear, rain, heavy_rain, missing) | n/a | n/a | 0.2326 | 4 | significant drift |


## Responsible AI

### (i) Fairness by city (test set, at the chosen threshold 0.58)

| city | orders | positives | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5758 | 0.1588 | 0.1979 |
| Delhi | 450 | 25 | 0.1667 | 0.6 | 0.1412 | 0.2 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6552 | 0.1436 | 0.25 |
| Mumbai | 525 | 29 | 0.219 | 0.6897 | 0.1915 | 0.1739 |
| Pune | 473 | 41 | 0.1712 | 0.5122 | 0.1389 | 0.2593 |

Demographic parity difference (largest minus smallest selection rate): 0.0523. Equal-opportunity difference (largest minus smallest true-positive rate): 0.1775. Selection ratio (lowest divided by highest selection rate): 0.7612 (below 0.80, flagged).

### (ii) Privacy classification of every column and key of the generated data files

| file | column or key | classification | reason | decision |
|---|---|---|---|---|
| restaurants.csv | restaurant_id | non-identifying | identifies a business, not a person | keep |
| restaurants.csv | cuisine | non-identifying | business attribute | keep |
| restaurants.csv | rating | non-identifying | business attribute | keep |
| restaurants.csv | avg_prep_min | non-identifying | business attribute | keep |
| restaurants.csv | price_tier | non-identifying | business attribute | keep |
| customers.csv | customer_id | direct identifier | points to exactly one person | pseudonymise before sharing; never in logs |
| customers.csv | city | quasi-identifier | combined with behaviour it narrows a person down | keep; generalise if published |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | promo_share | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | late_night_share | quasi-identifier | behavioural profile, can reveal habits | keep for analysis only |
| orders.csv | order_id | direct identifier | links to one person's order | pseudonymise before sharing; never in logs |
| orders.csv | customer_id | direct identifier | points to exactly one person | pseudonymise before sharing; never in logs |
| orders.csv | restaurant_id | quasi-identifier | with time and city it can single out an order | keep; do not log with other fields |
| orders.csv | order_ts | quasi-identifier | exact time plus place can single out an order | keep for analysis; not in logs |
| orders.csv | city | quasi-identifier | location proxy | keep |
| orders.csv | items | non-identifying | basket size | keep |
| orders.csv | order_value_inr | quasi-identifier | extreme baskets are unique | keep; not in logs |
| orders.csv | distance_km | quasi-identifier | proxy for the home location | keep; not in logs |
| orders.csv | prep_time_min | non-identifying | kitchen attribute | keep |
| orders.csv | rider_load | non-identifying | operational attribute | keep |
| orders.csv | weather | non-identifying | environment | keep |
| orders.csv | payment_mode | non-identifying | category with few values | keep |
| orders.csv | promo_used | non-identifying | binary flag | keep |
| orders.csv | delivery_time_min | non-identifying | outcome | keep |
| orders.csv | cancelled | non-identifying | outcome | keep |
| orders.csv | refund_issued | non-identifying | outcome | keep |
| anomaly_truth.csv | order_id | direct identifier | links to one person's order | use only for scoring detectors |
| interactions.csv | user_id | direct identifier | pseudonymous panel id, re-linkable to a taste profile | pseudonymise before sharing |
| interactions.csv | restaurant_id | non-identifying | identifies a business | keep |
| interactions.csv | rating | quasi-identifier | combined with user_id it reveals taste | keep with the id pseudonymised |
| tickets.csv | ticket_id | direct identifier | record id of a person's complaint | pseudonymise before sharing |
| tickets.csv | text | direct identifier | free text can hold names, phone numbers and addresses | mask personal data before storing or sharing |
| tickets.csv | category | non-identifying | label | keep |
| help_center.json | doc_id | non-identifying | policy identifier | keep |
| help_center.json | text | non-identifying | public policy text | keep |
| golden_set.json | question | non-identifying | test question written for this exercise | keep |
| golden_set.json | expected_doc_id | non-identifying | policy identifier | keep |

Pseudonymisation replaces identifiers with a token while a mapping that can re-identify the person still exists somewhere. Anonymisation removes identifiers irreversibly, so nobody can re-identify the person.

### (iv) Human oversight

Band edges come from the Stage 2 cost sweep: the upper edge is the cost-optimal threshold 0.58; the lower edge 0.44 is the lowest threshold whose training out-of-fold cost is within 10 percent of the minimum. A call costs INR 15 (from the brief); an automated message is assumed to cost INR 5 (an assumption, the brief gives no figure).

| band | action | orders_per_1000 | cancellations_per_1000_in_band | action_cost_per_1000_inr |
|---|---|---|---|---|
| low risk (p below 0.44) | no action | 689.8 | 18.4 | 0.0 |
| medium risk (0.44 to below 0.58) | proactive confirmation message (automated) | 125.0 | 7.9 | 625.0 |
| high risk (0.58 and above) | human support call | 185.2 | 39.3 | 2778.0 |


## My interpretation

### Why the minority-share gate is configurable
The 5 percent minority-class threshold is configurable because cancellation is naturally a rare event, and a strict threshold could wrongly reject a valid dataset with a lower cancellation rate.

### Latency
Across 200 simulated requests the latency was P50 12.06 ms, P95 16.37 ms and P99 18.14 ms, with 0 errors. P99 matters more than the average because it is what the slowest 1 percent of customers experience, and an average can hide those occasional delays.

### Drift and the retraining rule
Without the shift, no input showed drift: every PSI was below 0.1 (the largest was 0.0031 for `distance_km`). In the shifted copy, `distance_km` (PSI 4.89) and weather (PSI 0.2326, heavy rain raised from about 8 to 25 percent) both showed significant drift, and the other inputs did not move.

Retraining rule: a PSI below 0.1 needs no action, and a PSI from 0.1 to 0.2 on any input is monitored more closely. A PSI above 0.2 on an input the model uses triggers an investigation, and we retrain only if the model's performance has actually dropped and the retrained model passes all release gates.

### Fairness
At the chosen threshold the selection ratio across the five cities was 0.7612 (below 0.80, so flagged), the demographic parity difference was 0.0523 and the equal-opportunity difference was 0.1775. The true-positive rate ranged from 0.512 in Pune to 0.690 in Mumbai.

These results need careful reading because each city has only 25 to 41 cancellations, so the rates are unstable, and city plays no part in how this synthetic data generates cancellations, which suggests the gaps are mostly chance. One possible mitigation is a separate threshold for each city to even out selection rates, but this adds complexity and may lower overall recall or raise the cost, so it trades fairness against performance.

### Privacy
Pseudonymisation replaces identifying information with an artificial identifier, while a separate mapping that can reconnect the data to a person still exists. Anonymisation removes identifying information irreversibly, so a person cannot reasonably be re-identified.

For prediction logs, my decision is to store no identifiers at all. The logs contain only the timestamp, model version, endpoint, prediction, confidence and latency, never the raw request body or personal data.

### Human Oversight
The cancellation-risk model uses three bands, with edges taken from the cost sweep (the upper edge is the chosen threshold 0.58, the lower edge 0.44 is the lowest threshold whose cost is within 10 percent of the minimum):

| Risk band | Action | Orders per 1,000 | Cancellations per 1,000 in band | Action cost per 1,000 orders |
|---|---|---:|---:|---:|
| Low (below 0.44) | No action | 689.8 | 18.4 | INR 0 |
| Medium (0.44 to 0.58) | Proactive confirmation message | 125.0 | 7.9 | INR 625 |
| High (0.58 and above) | Human support call | 185.2 | 39.3 | INR 2,778 |

A call costs INR 15, taken from the brief. The INR 5 cost for an automated message is my own assumption, because the brief gives no figure. The high band catches most of the cancellations at a modest cost, while the medium band catches few (about 6 percent of its orders), which is why it only gets the cheap automated action.
