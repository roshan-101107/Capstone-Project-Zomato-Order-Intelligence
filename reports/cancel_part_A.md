## 1. Framing and imbalance

Positive class: cancelled = 1.

| set | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

Accuracy of a 'never cancelled' dummy on the test set: 0.9344. Precision-recall AUC of a no-skill classifier (equal to the positive rate): 0.0656.

## 2. Leakage demonstration

A logistic regression that was given refund_issued and delivery_time_min reaches a test ROC-AUC of 0.9978 (reporting figure only). These columns are recorded after the order outcome, so they are not available at order time and are removed from everything that follows.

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
