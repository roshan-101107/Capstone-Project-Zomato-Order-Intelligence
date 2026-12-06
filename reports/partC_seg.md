## 1. Segmentation (K-Means on the four standardised behaviour columns, 10 initialisations, seed 42)

| K | within_cluster_SS | drop_from_previous_K_pct | dunn_index |
|---|---|---|---|
| 2 | 3587.04 |  | 0.174 |
| 3 | 900.64 | 74.9 | 0.3342 |
| 4 | 811.79 | 9.9 | 0.0108 |
| 5 | 741.75 | 8.6 | 0.0138 |
| 6 | 702.15 | 5.3 | 0.0282 |
| 7 | 667.21 | 5.0 | 0.0282 |

Highest Dunn index at K = 3. Chosen K = 3.

## 2. Segment profiles (unscaled means)

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0.0 | 338.0 | 5.08 | 647.27 | 0.15 | 0.4 |
| 1.0 | 842.0 | 3.06 | 280.62 | 0.1 | 0.05 |
| 2.0 | 620.0 | 9.01 | 421.31 | 0.45 | 0.1 |

## 3. PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0 |

Components needed to keep 95 percent of the variance: 3. The ratios sum to 1.000000.

PCA coordinates of each cluster centroid:

| segment | PC1 | PC2 |
|---|---|---|
| 0.0 | 1.434 | 2.23 |
| 1.0 | -1.511 | 0.04 |
| 2.0 | 1.27 | -1.27 |
