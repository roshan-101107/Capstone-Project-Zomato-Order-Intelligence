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

### Choice of K

The within-cluster sum of squares falls by 74.9 percent from K = 2 to K = 3 and by only about 9.9 to 5.0 percent afterwards, so the elbow is at K = 3. The Dunn index is highest at K = 3 (0.334) and collapses at K = 4 (0.011). Together, these metrics justify K = 3 because the elbow shows diminishing improvements beyond three clusters, while the Dunn index confirms that three clusters provide the best separation and compactness.

### Segment names and actions

**Segment 0 – Premium Late-Night Customers:** 338 customers, 5.08 orders a month, INR 647 per order, promo share 0.15 and late-night share 0.40. These customers spend more per order and frequently order late at night. Offer premium restaurant recommendations and late-night exclusive deals to retain them.

**Segment 1 – Occasional Budget Customers:** 842 customers, 3.06 orders a month, INR 281 per order, promo share 0.10 and late-night share 0.05. These customers order less frequently and spend less per transaction. Encourage repeat purchases through affordable meal combos and targeted loyalty rewards.

**Segment 2 – Frequent Deal Seekers:** 620 customers, 9.01 orders a month, INR 421 per order, promo share 0.45 and late-night share 0.10. These customers order frequently and respond strongly to promotions. Offer personalised discounts and subscription-based deals to maintain their loyalty while encouraging higher order values.

### PCA

The first two components keep 93.87 percent of the variance and 3 components are needed for 95 percent. PCA assumes that relationships between features can be represented through linear combinations, so it may not capture complex nonlinear patterns in customer behaviour. Additionally, the components combine multiple original features, making them harder to interpret and explain to a business audience.

### Which anomaly method to deploy

I would deploy the z-score rule: in my table it flagged exactly 120 orders, all true anomalies (F1 1.0), while the IQR rule raised 36 false alarms (precision 0.77) and the isolation forest depended on contamination (F1 0.975 at 0.01, only 0.67 at 0.005 and 0.02). A z-score rule fails when strong skew and many extreme values inflate the mean and standard deviation, masking anomalies. Skewness here is 10.46, so skew is present, but masking did not occur because only about 1 percent of orders are extreme and they lie very far out. I would still monitor it as new data arrives.

### Recommender

The item-based RMSE is 0.9853, lower than 1.1826 for the global mean. With a sparsity of 0.918, each user has rated only about 6.6 restaurants on average, so one global average cannot reflect that users rate at very different levels. The item-based predictor starts from each user's own mean and adjusts it using restaurants similar to the ones that user rated. The same sparsity limits it: users with very few ratings, like user 3, often get only their own mean as the prediction. The top-5 recommendation lists exclude restaurants the user has already rated.
