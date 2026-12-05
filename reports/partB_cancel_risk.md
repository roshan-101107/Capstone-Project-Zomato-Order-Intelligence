# Part B, Stage 2: cancellation-risk classifier

## 1. Framing and imbalance

Positive class: cancelled = 1.

| set | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

Accuracy of a 'never cancelled' dummy on the test set: 0.9344. Precision-recall AUC of a no-skill classifier (equal to the positive rate): 0.0656.


## 2. Leakage demonstration

A logistic regression that was given refund_issued and delivery_time_min reaches a test ROC-AUC of 0.9978 (reporting figure only). These columns are recorded after the order outcome, so they are not available at order time and are removed from everything that follows.


Additions to the leakage register:

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | recorded after the order outcome; leaks the label (see leakage demo) |
| delivery_time_min | excluded | only known after delivery or cancellation |
| prep_time_min | excluded | this order's actual kitchen time is not known at order time; the restaurant's usual avg_prep_min is used |
| rider_load | kept | known when the rider is assigned |
| order_id, customer_id, is_value_outlier, cancelled | excluded | identifiers, a helper flag and the target |

## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)

| model | TN | FP | FN | TP | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| logistic default (threshold 0.5) | 2228 | 7 | 144 | 13 | 0.65 | 0.0828 | 0.1469 |
| logistic class weights (threshold 0.5) | 1652 | 583 | 41 | 116 | 0.166 | 0.7389 | 0.271 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and asserted equal to the library values.

The five test orders with the highest predicted probability, class prediction against probability:

| test_row | predicted_probability | predicted_class_at_0.5 | actual |
|---|---|---|---|
| 373.0 | 0.8451 | 1.0 | 1.0 |
| 911.0 | 0.8223 | 1.0 | 1.0 |
| 2138.0 | 0.7518 | 1.0 | 1.0 |
| 2315.0 | 0.722 | 1.0 | 1.0 |
| 471.0 | 0.7087 | 1.0 | 0.0 |

## 4. Five approaches, stratified 5-fold cross-validation on the training set (same folds, random_state 42)

SMOTE is applied only inside each training fold through an imblearn Pipeline; the validation fold and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| a_logreg_default | 0.5152 | 0.0543 | 0.0977 | 0.2605 | 0.0343 | 0.7791 |
| b_logreg_class_weight | 0.1526 | 0.6854 | 0.2495 | 0.2513 | 0.0322 | 0.7768 |
| c_logreg_smote | 0.1514 | 0.6806 | 0.2477 | 0.2487 | 0.0313 | 0.7733 |
| d_forest_class_weight | 0.2455 | 0.4154 | 0.3079 | 0.2501 | 0.0366 | 0.7674 |
| e_xgboost_scale_pos_weight | 0.1704 | 0.647 | 0.2696 | 0.2685 | 0.031 | 0.7791 |

Best by mean cross-validated PR-AUC: e_xgboost_scale_pos_weight. Gap to the runner-up (a_logreg_default): 0.0080, against a fold standard deviation of 0.0310. This is a near-tie (gap below one fold standard deviation); the stated criterion still decides.

## 5. Decision tree and pruning (Gini criterion)

| tree | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|
| unpruned | 1.0 | 0.0809 | 0.9191 |
| pruned (max_depth 4, min_samples_leaf 40) | 0.2145 | 0.215 | -0.0005 |

Root Gini impurity by hand (1 - sum of squared class proportions) = 0.12229161; library value 0.12229161; assertion passed (difference below 1e-9).

Rules of the pruned tree (depth at most 4):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.10
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.22
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.22
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- class: 0

```

## 6. Threshold chosen by business cost (training out-of-fold predictions only)

A missed cancellation (false negative) costs INR 120; an unnecessary flag (false positive) costs INR 15. Cost per 1,000 orders = (120 x FN + 15 x FP) / orders x 1000.

Cost per 1,000 orders on training out-of-fold predictions (every 0.05 shown; the full 0.01 sweep is in experiments/cancel_cost_sweep.csv):

| threshold | cost_per_1000 |
|---|---|
| 0.0 | 13582.8 |
| 0.1 | 12497.9 |
| 0.2 | 11087.0 |
| 0.2 | 9782.6 |
| 0.2 | 8704.0 |
| 0.3 | 7779.1 |
| 0.4 | 7100.2 |
| 0.4 | 6495.1 |
| 0.4 | 6154.9 |
| 0.5 | 5858.6 |
| 0.6 | 5795.9 |
| 0.6 | 5728.5 |
| 0.6 | 5756.7 |
| 0.7 | 5893.1 |
| 0.8 | 6115.7 |
| 0.8 | 6515.5 |
| 0.8 | 6998.3 |
| 0.9 | 7465.5 |
| 1.0 | 7826.1 |

Chosen threshold (lowest cost): 0.58.

Test-set results (the threshold was fixed before looking at the test set); test PR-AUC 0.3477:

| threshold | TN | FP | FN | TP | precision | recall | cost_per_1000 |
|---|---|---|---|---|---|---|---|
| chosen threshold 0.58 | 1886 | 349 | 63 | 94 | 0.2122 | 0.5987 | 5349.1 |
| default 0.5 | 1740 | 495 | 53 | 104 | 0.1736 | 0.6624 | 5763.0 |

For reference, flagging nothing costs 7876.3 and flagging every order costs 14015.5 per 1,000 orders.

## 7. SHAP explanation (TreeExplainer on the XGBoost model, test set)

Global importance, five features with the highest mean absolute SHAP value:

| feature | mean_abs_shap |
|---|---|
| rider_load | 0.47780001163482666 |
| distance_km | 0.438400000333786 |
| order_value_inr | 0.4235000014305115 |
| payment_mode_cod | 0.41990000009536743 |
| promo_used | 0.23280000686645508 |

Base value (log-odds): 0.0837. For each order, base value plus the sum of its SHAP values equals the raw margin to within 1e-4 (asserted).

### highest predicted risk (test row 2315, predicted risk 0.9504)

Base 0.0837 + sum of SHAP 2.8689 = 2.9526; raw margin 2.9526.

| feature | feature_value | shap | sign |
|---|---|---|---|
| distance_km | 2.4 | 0.7715 | + |
| weather_heavy_rain | 1.0 | 0.758 | + |
| payment_mode_cod | 1.0 | 0.5433 | + |

### near the median (test row 1269, predicted risk 0.2944)

Base 0.0837 + sum of SHAP -0.9578 = -0.8741; raw margin -0.8741.

| feature | feature_value | shap | sign |
|---|---|---|---|
| order_value_inr | -0.34 | -1.2311 | - |
| payment_mode_cod | 1.0 | 0.9634 | + |
| promo_used | 1.538 | -0.3931 | - |

### lowest predicted risk (test row 412, predicted risk 0.0145)

Base 0.0837 + sum of SHAP -4.3026 = -4.2189; raw margin -4.2189.

| feature | feature_value | shap | sign |
|---|---|---|---|
| order_value_inr | -0.33 | -1.3493 | - |
| rider_load | -1.417 | -0.8865 | - |
| distance_km | -0.819 | -0.7014 | - |

## 8. Saved artefacts

models/cancel_pipeline.joblib (0.05 MB, build_features is its first step) and models/cancel_threshold.json (threshold 0.58). Load model files only from sources you trust.


## 9. My interpretation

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
