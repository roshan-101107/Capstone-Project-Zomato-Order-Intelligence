# Model card: delivery-time (ETA) model

## Intended Use
The model predicts the estimated delivery time (ETA) at the moment a customer places an order. It helps customers understand the expected delivery duration. It is not intended for tasks that need the actual kitchen preparation time.

## Training Data
The model was trained on 9,568 synthetic order records (the training part of an 80/20 split with random seed 42). A Lasso regression pipeline was used, with `build_features` as the first processing step. Only features available at order time were used, and `prep_time_min` was excluded to prevent data leakage.

## Metrics
The model achieved a test RMSE of 5.584 minutes, MAE of 4.15 minutes and R-squared of 0.857, against a baseline RMSE of 14.75 minutes (62.1 percent lower).

Performance varied across distance bands, with RMSE values of 4.185 (short), 4.784 (medium) and 5.695 (long). Bengaluru recorded the lowest city-wise RMSE (5.28) and Pune the highest (6.263). The 91 test orders with missing distance had a much higher RMSE of 14.171, which is why the API requires `distance_km`.

## Limitations
Accuracy decreases as delivery distance increases. Missing distance information strongly affects predictions, and random variation in delivery conditions cannot be captured. The model is trained on synthetic data, so real-world performance may differ.

## Ethical Considerations
Overly optimistic delivery estimates can damage customer trust. For longer-distance orders, showing an estimated time range instead of a single value gives more realistic expectations. No personal customer information is used as a model feature.