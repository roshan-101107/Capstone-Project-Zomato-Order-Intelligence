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