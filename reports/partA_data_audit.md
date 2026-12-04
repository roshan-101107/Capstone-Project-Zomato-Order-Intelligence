# Part A: data audit

## 1. Cleaning log

| step | rows | missing |
|---|---|---|
| raw file | 12400 | 1245 |
| step 1: remove duplicates | 12000 | 1200 |
| step 2: standardise strings | 12000 | 1440 |
| step 3: correct types | 12000 | 1440 |
| step 4: remove impossible values | 11960 | 1437 |
| split and outlier flag: train | 9568 | 1148 |
| split and outlier flag: test | 2392 | 289 |
| imputation: train | 9568 | 0 |
| imputation: test | 2392 | 0 |

Fences for order_value_inr (from the training set only): -589.0 to 2059.0.

## 2. Outlier flags (rows are flagged, not removed)

| set | rows | flagged_outliers |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

## 3. Imputation values (medians and mode from the training set only)

| column | fill_value |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

## 4. Merge (restaurants and customers, no unmatched rows)

Merged training rows: 9568.

### 4a. Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.063 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.051 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### 4b. Percentage of orders over 60 minutes by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 5. NumPy check (no row loops)

Mean delivery time matrix (rows = city, columns = weather):

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.683 | 65.616 | 57.988 |
| Delhi | 51.388 | 64.714 | 57.213 |
| Hyderabad | 51.418 | 65.839 | 56.65 |
| Mumbai | 51.495 | 64.611 | 58.15 |
| Pune | 51.621 | 67.694 | 57.215 |

Maximum absolute difference from pandas: percentages 0.0, matrix 2.842170943040401e-14. Both are below 1e-6.
