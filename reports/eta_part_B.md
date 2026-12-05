## 4. Tree ensembles (ETA validation split: 80/20 of the training set, seed 42)

Random forest (200 trees, min_samples_leaf 10): out-of-bag R-squared 0.8361, R-squared on the ETA validation split 0.8341, validation RMSE 5.828.

Top five features of the random forest by two methods (permutation importance is measured on the validation split):

| rank | impurity_feature | impurity | permutation_feature | permutation |
|---|---|---|---|---|
| 1 | distance_km | 0.6966 | distance_km | 1.0374 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 0.2017 |
| 3 | dist_x_rain | 0.0578 | dist_x_rain | 0.0919 |
| 4 | rider_load | 0.0276 | is_peak | 0.0425 |
| 5 | is_peak | 0.0245 | rider_load | 0.0406 |

XGBoost with early stopping (patience 50) on the same validation split: best iteration 148, validation RMSE 5.519.

## 5. Tuning

Grid search (random forest, 6 configurations, 5-fold CV): best CV RMSE 5.841 with {'model__max_depth': 12, 'model__min_samples_leaf': 5}.

Randomised search (XGBoost, 20 sampled configurations, 5-fold CV, no early stopping inside the search): best CV RMSE 5.527 with {'model__colsample_bytree': np.float64(0.8832290311184181), 'model__learning_rate': np.float64(0.023705208973244442), 'model__max_depth': 3, 'model__min_child_weight': 8, 'model__n_estimators': 591, 'model__subsample': np.float64(0.9754210836063001)}.
