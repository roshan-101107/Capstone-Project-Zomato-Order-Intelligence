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
