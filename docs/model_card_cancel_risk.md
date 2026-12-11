# Model card: cancellation-risk model

## Intended Use
The model identifies orders with a higher risk of cancellation at the time of placement, so the platform can act early, for example by confirming the order with the customer. It must not be used to block customers or to make decisions against individuals.

## Training Data
The model used the same 80/20 split. The training set contained 626 cancelled orders, about 6.5 percent of the data. XGBoost with `scale_pos_weight` was selected by cross-validated PR-AUC, where it performed almost the same as logistic regression (a near-tie). A classification threshold of 0.58 was chosen by business cost using training out-of-fold predictions.

## Metrics
The model achieved a test PR-AUC of 0.348, about five times the no-skill baseline of 0.0656. At the threshold of 0.58 it achieved 60 percent recall and 21 percent precision. The estimated cost was INR 5,349 per 1,000 orders, against INR 7,876 when no order is flagged.

Results by city at the chosen threshold:

| City | Orders | Cancellations | Selection rate | True-positive rate | False-positive rate | Precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5758 | 0.1588 | 0.1979 |
| Delhi | 450 | 25 | 0.1667 | 0.6000 | 0.1412 | 0.2000 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6552 | 0.1436 | 0.2500 |
| Mumbai | 525 | 29 | 0.2190 | 0.6897 | 0.1915 | 0.1739 |
| Pune | 473 | 41 | 0.1712 | 0.5122 | 0.1389 | 0.2593 |

The selection ratio (lowest divided by highest selection rate) is 0.7612, below the 0.80 line.

## Limitations
The model has moderate predictive ability, and cancellation is a rare event. With only 25 to 41 cancellations per city, city-wise comparisons are unstable. Class weighting inflates the predicted probabilities. The model is trained on synthetic data, so real-world performance may differ.

## Ethical Considerations
Cash-on-delivery customers are flagged more often, which could lead to unfair treatment. Flagged customers should only receive a proactive confirmation call and must never be denied service. A human must review any high-risk action.