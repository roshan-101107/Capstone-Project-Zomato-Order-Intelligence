# Part B, Stage 1: delivery-time (ETA) model

## 0. Problem framing

Target: delivery_time_min (minutes). Problem type: regression. Success metric: RMSE in minutes. Baseline: predict the training-set mean (53.917 min) for every order; its test RMSE is 14.750. Success criterion: final test RMSE at most 10.325 (a 30 percent reduction).

## 1. Features and leakage register

build_features is the first step of every pipeline (FunctionTransformer with freq_counts). The restaurant counts use no target, so they are computed once on the whole training set. Linear-family models use OneHotEncoder(drop='first'); tree models keep the full encoding. All imputation, scaling and encoding are fitted on training data only.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, carries no information about this order's delay |
| customer_id | excluded | identifier; customer attributes are not used for ETA |
| restaurant_id | replaced | turned into restaurant_freq and joined restaurant attributes |
| order_ts | replaced | turned into hour, peak flag, hour_sin and hour_cos |
| delivery_time_min | excluded | this is the target |
| cancelled | excluded | outcome of the order, unknown when the estimate is shown |
| refund_issued | excluded | recorded after the order outcome (leaky by construction) |
| prep_time_min | excluded | this order's actual kitchen time is only known after cooking; the restaurant's usual avg_prep_min is used instead |
| rider_load | kept | known when the rider is assigned, before the estimate is shown |
| is_value_outlier | excluded | helper flag from Part A, not an order-time fact |

## 2. Linear and distance-based models

Linear regression: CV RMSE 5.416 (std 0.169), validation RMSE 5.414.

Three largest coefficients (numeric features are standardised, so a numeric coefficient is minutes per one standard deviation; a dummy is the difference from its baseline category):

| feature | coefficient |
|---|---|
| weather_heavy_rain | 14.03 |
| distance_km | 11.502 |
| weather_rain | 5.96 |

Baseline categories (first alphabetically, dropped by drop='first'): city Bengaluru, weather clear, payment_mode card, cuisine Biryani, distance_band 0-2km.

kNN: mean cross-validated RMSE for each k (odd k from 3 to 31):

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3.0 | 7.9891 | 0.2286 |
| 5.0 | 7.5652 | 0.2213 |
| 7.0 | 7.3757 | 0.2225 |
| 9.0 | 7.2994 | 0.2263 |
| 11.0 | 7.2808 | 0.2143 |
| 13.0 | 7.2684 | 0.1985 |
| 15.0 | 7.2597 | 0.1995 |
| 17.0 | 7.2628 | 0.1963 |
| 19.0 | 7.2776 | 0.2025 |
| 21.0 | 7.2922 | 0.2151 |
| 23.0 | 7.3138 | 0.2268 |
| 25.0 | 7.3379 | 0.2406 |
| 27.0 | 7.353 | 0.2322 |
| 29.0 | 7.362 | 0.2287 |
| 31.0 | 7.3776 | 0.2281 |

Chosen k = 15 (lowest mean CV RMSE); validation RMSE 7.166.

## 3. Regularisation (penalty chosen by 5-fold CV over a logarithmic grid)

### Ridge

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.001 | 5.4164 | 0.169 |
| 0.00422 | 5.4164 | 0.169 |
| 0.01778 | 5.4164 | 0.169 |
| 0.07499 | 5.4164 | 0.1691 |
| 0.31623 | 5.4164 | 0.1691 |
| 1.33352 | 5.4164 | 0.1691 |
| 5.62341 | 5.4167 | 0.1692 |
| 23.71374 | 5.4224 | 0.1698 |
| 100.0 | 5.4806 | 0.1724 |

Chosen alpha = 0.001; validation RMSE 5.414.

### Lasso

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.001 | 5.4157 | 0.169 |
| 0.00422 | 5.4141 | 0.1688 |
| 0.01778 | 5.4141 | 0.1691 |
| 0.07499 | 5.4398 | 0.1696 |
| 0.31623 | 5.7786 | 0.1742 |
| 1.33352 | 6.7486 | 0.1652 |
| 5.62341 | 10.6747 | 0.2207 |
| 23.71374 | 14.5551 | 0.2913 |
| 100.0 | 14.5551 | 0.2913 |

Chosen alpha = 0.00422; validation RMSE 5.410.

Lasso sets 6 coefficients exactly to zero: ['hour_sin', 'rating', 'city_Pune', 'payment_mode_cod', 'payment_mode_wallet', 'cuisine_Pizza']. (A zeroed dummy means 'no different from its baseline category'.)

### ElasticNet

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.001 | 5.4162 | 0.1691 |
| 0.00422 | 5.4189 | 0.1694 |
| 0.01778 | 5.4548 | 0.1714 |
| 0.07499 | 5.6691 | 0.1752 |
| 0.31623 | 6.2275 | 0.1795 |
| 1.33352 | 8.2527 | 0.2108 |
| 5.62341 | 12.3759 | 0.2587 |
| 23.71374 | 14.5551 | 0.2913 |
| 100.0 | 14.5551 | 0.2913 |

Chosen alpha = 0.001; validation RMSE 5.411.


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


## 6. Final model and test result

Chosen by the lowest cross-validated RMSE: run lasso_best (Lasso), CV RMSE 5.414. It was refitted on the whole training set and evaluated once on the test set.

| model | test_rmse | test_mae | test_r2 | baseline_rmse | improvement_pct |
|---|---|---|---|---|---|
| Lasso | 5.584 | 4.151 | 0.8567 | 14.75 | 62.1 |

The 30 percent target (10.325) is met: True.

## 7. Residual and segment analysis (test set)

Residual (actual minus predicted): mean 0.013, standard deviation 5.585.

RMSE by city:

| city | orders | rmse |
|---|---|---|
| Bengaluru | 518.0 | 5.28 |
| Delhi | 450.0 | 5.485 |
| Hyderabad | 426.0 | 5.432 |
| Mumbai | 525.0 | 5.43 |
| Pune | 473.0 | 6.263 |

RMSE by distance band (cut points 2 km and 5 km; orders with missing distance are a separate row):

| segment | orders | rmse | residual_std |
|---|---|---|---|
| short (<=2 km) | 540 | 4.185 | 4.185 |
| medium (2-5 km) | 1075 | 4.784 | 4.785 |
| long (>5 km) | 686 | 5.695 | 5.697 |
| distance missing | 91 | 14.171 | 14.171 |

## 8. Saved artefact

models/eta_pipeline.joblib, 0.00 MB, SHA-256 4ba7109913594c02bc4a7ee5a7eef199db3e73983407aa817dd1eb460a059ad2. A model file must never be loaded from an untrusted source, because loading a pickle can run arbitrary code.

## 9. My interpretation

### Which model won and why

Lasso won because it had the lowest cross-validated RMSE (5.414), compared with 5.527 for the best XGBoost and 5.841 for the random forest. A linear model can win here because the delivery time in this data is built almost like a straight formula of distance, weather, rider load and peak hour, so extra flexibility from trees does not help.

### Importance rankings

By both impurity importance and permutation importance, the top features of the random forest are distance_km, avg_prep_min and dist_x_rain. The two methods can disagree on close features (for example rider_load and is_peak swapped places) because impurity importance comes from how the trees split on the training data, while permutation importance measures how much the validation score drops when a column is shuffled.

### Regularisation

Lasso set 6 coefficients exactly to zero: hour_sin, rating, city_Pune, payment_mode_cod, payment_mode_wallet and cuisine_Pizza. A zeroed dummy means that category is no different from its baseline category. Lasso can reach exactly zero because its penalty adds up absolute coefficient sizes, which has a sharp corner at zero, while Ridge squares them and only shrinks coefficients smoothly without reaching zero.

### Errors by distance and city

The RMSE by distance band was 4.185 for short, 4.784 for medium and 5.695 for long trips, so errors grow with distance. This means the ETA for long trips should be shown as a range instead of one exact number. Pune was the weakest city (6.263), but it has only 473 test orders, so I would not read much into it.

### Limitations

For the 91 test orders with missing distance, the RMSE is 14.171, almost as bad as the baseline, because distance is the strongest driver and the model has to fill it with the median. The API should therefore require distance_km. The model also cannot predict the random noise in delivery time.

### Result in business words

The final test RMSE is 5.584 minutes against a baseline of 14.75, a reduction of 62.1 percent, so the 30 percent target is met. A typical estimate is off by about 4 minutes on average (MAE 4.15).
