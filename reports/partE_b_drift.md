## Drift detection (reference: data/train.csv)

Two-sample Kolmogorov-Smirnov test and Population Stability Index (10 bins at the reference quantiles, duplicate edges dropped, 1e-4 for empty bins). PSI below 0.1: no drift; 0.1 to 0.2: monitor; above 0.2: significant drift. Missing values are ignored for numeric inputs; for weather, missing is its own category.

### (a) test.csv against the reference

| input | KS statistic | KS p-value | PSI | bins used | flag |
|---|---|---|---|---|---|
| items | 0.008 | 1 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.886 | 0.0017 | 10 | no drift |
| distance_km | 0.0142 | 0.847 | 0.0031 | 10 | no drift |
| prep_time_min (not a model feature) | 0.0144 | 0.832 | 0.003 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.008 | 1 | 0.0 | 1 | no drift |
| weather (clear, rain, heavy_rain, missing) | n/a | n/a | 0.0007 | 4 | no drift |

### (b) shifted copy of test.csv (distance_km + 4; 414 rows relabelled heavy_rain so that it makes up 25 percent, 598 of 2392 rows)

| input | KS statistic | KS p-value | PSI | bins used | flag |
|---|---|---|---|---|---|
| items | 0.008 | 1 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.886 | 0.0017 | 10 | no drift |
| distance_km | 0.6178 | 3.41e-321 | 4.8945 | 10 | significant drift |
| prep_time_min (not a model feature) | 0.0144 | 0.832 | 0.003 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.008 | 1 | 0.0 | 1 | no drift |
| weather (clear, rain, heavy_rain, missing) | n/a | n/a | 0.2326 | 4 | significant drift |
