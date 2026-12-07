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