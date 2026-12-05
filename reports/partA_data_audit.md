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

## 6. Exploratory analysis (training set only)

### 6a. Skewness before and after a log transform

| column | skew_before_log | skew_after_log |
|---|---|---|
| delivery_time_min | 0.7173 | -0.073 |
| order_value_inr | 10.5778 | 0.6741 |

### 6b. The three features most correlated with delivery_time_min

| feature | correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.331 |

## 7. Data-quality table

| dimension | defect | rows_affected | fixed_in |
|---|---|---|---|
| accuracy | 25 orders with 0 items, 15 with negative distance | 40 | cleaning step 4 |
| completeness | missing distance, prep time, rider load or weather; 240 with text NA | 1382 | cleaning step 2 (NA) and imputation |
| consistency | 2400 day-first dates, 1438 city spelling/case issues, 1200 order values stored as text | 5038 | cleaning steps 2 and 3 |
| timeliness | timestamps outside 1 Jan to 30 Apr 2026 or in the future | 0 | none needed |

Note: the consistency total adds three defect counts that can overlap, so it is not a count of distinct rows.

## 8. Hypothesis tests (training set only, significance level 0.05)

### Test 1: delivery time, rain vs clear

- H0: mean delivery time is the same in clear and rainy weather.
- H1: mean delivery time differs between clear and rainy weather.
- Shapiro-Wilk p-values on 500-row samples: clear 2.17e-09, rain 9.23e-06. Both normal: False.
- Test used: Mann-Whitney U test.
- Test statistic: 89128.5000.
- p-value: 4e-15.
- Sample means: clear 51.50 min, rain 58.28 min.
- Significant at 0.05: True.

### Test 2: delivery time across the five cities

- H0: mean delivery time is the same in all five cities.
- H1: at least one city has a different mean delivery time.
- Test used: Kruskal-Wallis.
- Test statistic: 2.9936.
- p-value: 0.559.
- City means: {'Bengaluru': 54.114, 'Delhi': 53.734, 'Hyderabad': 53.51, 'Mumbai': 54.0, 'Pune': 54.169}.
- Significant at 0.05: False.

### Test 3: payment mode and cancellation (chi-square test of independence)

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- Test statistic (chi-square): 182.2249 with 3 degrees of freedom.
- p-value: 2.92e-39.
- Significant at 0.05: True.

### Test 4: 95 percent confidence interval for mean delivery time

- n = 9568, mean = 53.9166, standard deviation = 14.5575.
- Margin = 1.96 x s / sqrt(n) = 0.2917.
- 95 percent interval: 53.6249 to 54.2083 minutes.

## 9. My interpretation

### Skewness and correlations
Order value is the most lopsided column because a few orders have very high values. Its skewness was 10.58 before and 0.67 after the log transformation. Delivery time had a skewness of 0.72 before and -0.07 after. The feature most related to delivery time is `distance_km`, with a correlation of 0.78. This makes sense because longer distances generally take more time to deliver.

### Data quality
The consistency total is not the same as the number of distinct bad rows because a single row can have more than one issue. There were 0 rows for timeliness, which means all the records were within the expected date range.

### Test 1: rain vs clear
The Mann-Whitney U test was used instead of the t-test because the data was not normally distributed. The Shapiro p-values were 2.17e-09 for clear weather and 9.23e-06 for rainy weather.
The Mann-Whitney test p-value was 4.0e-15. Based on this, I reject H0. The average delivery time was 58.28 minutes during rain and 51.50 minutes during clear weather. So rain adds about 7 minutes to delivery time, which means customers should be shown a longer ETA during rainy conditions.
A Type I error means concluding that rain affects delivery time when it actually does not. A Type II error means concluding that rain does not affect delivery time when it actually does.

### Test 2: five cities
The Kruskal-Wallis test p-value was 0.559. Based on this, I do not reject H0. The city mean delivery times ranged from 53.51 minutes (Hyderabad) to 54.17 minutes (Pune). This means the cities perform about the same, so the business does not need a separate delivery-time rule for each city.

### Test 3: payment mode and cancellation
For cash on delivery, the observed number of cancelled orders was 247, while the expected number was 119.14. The p-value was 2.92e-39, so I reject H0.
This association does not prove that payment mode causes cancellation because other factors, such as customer behaviour or order issues, may also affect cancellations. For example, customers who choose cash may be a different group from those who pay online.

### Test 4: 95 percent confidence interval
The 95% confidence interval for average delivery time was 53.62 to 54.21 minutes, based on 9568 orders. A 95% confidence level means that if we repeated the sampling many times, around 95% of the calculated intervals would contain the true population mean.

### Use of the test set
The medians, the mode, the outlier fences, the skewness, the correlations and all four hypothesis tests were computed from the training set only. The data-quality table counts defects in the raw file before the split, so it is an audit of the original data, not a learned statistic.
