# Part C: customer segmentation, anomaly detection and recommendation

## 1. Segmentation (K-Means on the four standardised behaviour columns, 10 initialisations, seed 42)

| K | within_cluster_SS | drop_from_previous_K_pct | dunn_index |
|---|---|---|---|
| 2 | 3587.04 |  | 0.174 |
| 3 | 900.64 | 74.9 | 0.3342 |
| 4 | 811.79 | 9.9 | 0.0108 |
| 5 | 741.75 | 8.6 | 0.0138 |
| 6 | 702.15 | 5.3 | 0.0282 |
| 7 | 667.21 | 5.0 | 0.0282 |

Highest Dunn index at K = 3. Chosen K = 3.

## 2. Segment profiles (unscaled means)

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0.0 | 338.0 | 5.08 | 647.27 | 0.15 | 0.4 |
| 1.0 | 842.0 | 3.06 | 280.62 | 0.1 | 0.05 |
| 2.0 | 620.0 | 9.01 | 421.31 | 0.45 | 0.1 |

## 3. PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0 |

Components needed to keep 95 percent of the variance: 3. The ratios sum to 1.000000.

PCA coordinates of each cluster centroid:

| segment | PC1 | PC2 |
|---|---|---|
| 0.0 | 1.434 | 2.23 |
| 1.0 | -1.511 | 0.04 |
| 2.0 | 1.27 | -1.27 |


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


## 6. Item-based collaborative filtering

Matrix: 3000 users x 80 restaurants, 19694 ratings, sparsity 0.9179. 20 percent of the ratings (seed 42) were held out; similarities and user means were fitted on the other 80 percent.

Neighbour rule: the restaurants the user rated in training that have positive similarity to the target restaurant; the (at most) 10 with the highest similarity are kept (ties broken by smaller restaurant_id); prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). With no positive neighbour the user's mean is used; with no training rating at all, the global training mean.

| predictor | test_rmse |
|---|---|
| global mean | 1.1826 |
| item-based | 0.9853 |

Top-5 restaurants not already rated by the user, after refitting on all ratings:

| user_id | rank | restaurant_id | predicted_rating |
|---|---|---|---|
| 1.0 | 1.0 | 71.0 | 2.469076 |
| 1.0 | 2.0 | 58.0 | 2.343936 |
| 1.0 | 3.0 | 56.0 | 2.288605 |
| 1.0 | 4.0 | 46.0 | 2.282392 |
| 1.0 | 5.0 | 6.0 | 2.278685 |
| 2.0 | 1.0 | 42.0 | 4.781524 |
| 2.0 | 2.0 | 68.0 | 4.723649 |
| 2.0 | 3.0 | 10.0 | 4.698831 |
| 2.0 | 4.0 | 8.0 | 4.680101 |
| 2.0 | 5.0 | 59.0 | 4.644614 |
| 3.0 | 1.0 | 1.0 | 4.0 |
| 3.0 | 2.0 | 11.0 | 4.0 |
| 3.0 | 3.0 | 12.0 | 4.0 |
| 3.0 | 4.0 | 13.0 | 4.0 |
| 3.0 | 5.0 | 14.0 | 4.0 |


## 7. My interpretation


