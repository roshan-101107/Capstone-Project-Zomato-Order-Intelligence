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