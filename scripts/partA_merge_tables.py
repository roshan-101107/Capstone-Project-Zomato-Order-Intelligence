import pandas as pd
from src.analysis import build_merged, city_weather_table, late_share_by_city

train_imp = pd.read_csv("data/train_imputed.csv")
print("train_imputed rows:", len(train_imp))

merged = build_merged(train_imp)
print("merged rows:", len(merged), "| columns:", merged.shape[1])

table_a = city_weather_table(merged)
print(table_a)

table_b = late_share_by_city(merged)
print(table_b)