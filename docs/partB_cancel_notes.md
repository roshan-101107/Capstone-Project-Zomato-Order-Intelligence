### Why accuracy and ROC-AUC mislead here

The dummy model itself gives 93.4% accuracy because most orders are not cancelled. So, high accuracy doesn't mean the model is actually good. ROC-AUC is also misleading because its false-positive rate divides by the huge number of non-cancelled orders, so even many false alarms look like a small rate and the score stays flattering. In our results the cross-validated ROC-AUC is about 0.78, which sounds good, while the PR-AUC is only about 0.27. PR-AUC is more useful here because it focuses on identifying the rare cancellation cases. The no-skill PR-AUC is just 0.0656, so that is the bar a model has to beat.

### Leakage demonstration

The ROC-AUC reaches 0.998 when using `refund_issued` and `delivery_time_min`. However, both features contain information that becomes available only after the order is placed or processed. For example, `refund_issued` is recorded after the outcome, so it is 1 for every cancelled order. Using them would cause data leakage and give unrealistic results.

### Choosing the approach

XGBoost scored 0.2685 (mean cross-validated PR-AUC), while Logistic Regression scored 0.2605. The difference is only 0.008, with a fold standard deviation of 0.031. So, it's almost a tie, but based on our selection criteria, XGBoost is still the preferred model.

### Tree and pruning

The unpruned tree achieved 1.00 training performance but only 0.08 on testing, which clearly shows overfitting. After pruning, both scores came close to 0.215. This smaller gap shows that the model generalises much better to unseen data.

### Cost-based threshold

We selected 0.58 as the best threshold. It gives a test cost of INR 5,349 per 1,000 orders, compared to INR 5,763 at 0.5 and INR 7,876 when no orders are flagged. Missing a cancellation costs 8 times more than a false alarm, which on its own would push the best threshold down. The reason 0.58 is still above 0.5 is that XGBoost was trained with scale_pos_weight, which inflates its predicted probabilities, so its scores sit higher and the best cut-off moves up with them.

### What the model drives on (SHAP)

The five features with the highest mean absolute SHAP value are rider_load, distance_km, order_value_inr, payment_mode_cod and promo_used. SHAP helps us understand what is influencing the model instead of treating it like a black box.

- **Highest-risk order (risk 0.95):** This order is high risk mainly because of heavy rain, cash on delivery and a longer distance, which all push the risk up. Operations should prioritise confirming it.
- **Median-risk order (risk 0.29):** This order is medium risk because cash on delivery pushes the risk up, while a below-average order value and a promo push it down. Normal monitoring is enough.
- **Lowest-risk order (risk 0.015):** This order is low risk mainly because of a small basket, a light rider load and a short distance, which all push the risk down. It doesn't need special attention.

### Limitations

The model achieves 0.60 recall and 0.21 precision at the chosen threshold, so it still misses some cancellations and produces false alarms. However, it still reduces overall cost, from INR 7,876 to 5,349 per 1,000 orders, because missing a cancellation costs 8 times more than a false alarm, so catching 94 of 157 cancellations is worth the extra 349 confirmation calls. 