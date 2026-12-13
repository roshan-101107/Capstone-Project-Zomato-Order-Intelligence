import pandas as pd
from src.analysis import build_merged, skewness_table, top_correlations
from src.analysis import build_merged, skewness_table, top_correlations, data_quality_table
from src.cleaning import load_raw_orders 

train_imp = pd.read_csv("data/train_imputed.csv")
merged = build_merged(train_imp)

print("rows used (training set only):", len(merged))
print()
print(skewness_table(merged).round(4))
print()
print(top_correlations(merged).round(4))

print()
raw = load_raw_orders()
quality = data_quality_table(raw)
print(quality.to_string())  