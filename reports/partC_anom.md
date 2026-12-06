## 4. Anomaly detection (cleaned training and test orders together, median imputation)

120 of the 120 planted anomalies are present in the cleaned orders; recall is measured against those 120.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score (abs z > 3) | 120 | 120 | 1.0 | 1.0 | 1.0 |
| IQR rule (1.5 x IQR fences) | 156 | 120 | 0.7692 | 1.0 | 0.8696 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

## 5. Isolation-forest sensitivity

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| isolation forest (contamination 0.005) | 60 | 60 | 1.0 | 0.5 | 0.6667 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |
| isolation forest (contamination 0.02) | 240 | 120 | 0.5 | 1.0 | 0.6667 |

Skewness of order_value_inr on these orders: 10.457.
