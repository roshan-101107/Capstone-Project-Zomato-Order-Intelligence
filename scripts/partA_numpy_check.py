import numpy as np
import pandas as pd
from src.analysis import (
    build_merged,
    city_weather_table,
    late_share_by_city,
    numpy_tables,
)

train_imp = pd.read_csv("data/train_imputed.csv")
merged = build_merged(train_imp)

table_a = city_weather_table(merged)
table_b = late_share_by_city(merged)

cities, weathers, pct_late, mean_matrix = numpy_tables(merged)

print("cities:", list(cities))
print("weathers:", list(weathers))
print("NumPy pct over 60:", np.round(pct_late, 4))
print("NumPy mean matrix:")
print(np.round(mean_matrix, 3))

pandas_pct = table_b["pct_over_60"].to_numpy()
pandas_matrix = table_a.pivot(
    index="city", columns="weather", values="mean_delivery"
).to_numpy()

diff_pct = np.abs(pct_late - pandas_pct).max()
diff_matrix = np.abs(mean_matrix - pandas_matrix).max()

print("max abs difference, percentages:", diff_pct)
print("max abs difference, matrix:", diff_matrix)

assert diff_pct < 1e-6, "percentages differ from pandas"
assert diff_matrix < 1e-6, "matrix differs from pandas"
print("NumPy and pandas agree within 1e-6")