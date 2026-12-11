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