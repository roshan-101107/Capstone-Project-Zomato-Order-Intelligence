import os
import numpy as np
import pandas as pd

from src.cleaning import (
    load_raw_orders,
    clean_orders,
    assert_clean,
    split_orders,
    flag_outliers,
    impute_train_test,
    missing_cells,
)
from src.analysis import (
    build_merged,
    city_weather_table,
    late_share_by_city,
    numpy_tables,
)
from src.report import md_table

# ---------- clean, check, split, flag outliers, impute ----------
raw = load_raw_orders()
df, log = clean_orders(raw)
assert_clean(df)
print("all assertions passed")
print("cleaned row count:", len(df))

train, test = split_orders(df)
print("train rows:", len(train), "| test rows:", len(test))

train, test, low, high = flag_outliers(train, test)
train_out = int(train["is_value_outlier"].sum())
test_out = int(test["is_value_outlier"].sum())
print("outlier fences:", round(low, 1), "to", round(high, 1))
print("train outliers:", train_out, "| test outliers:", test_out)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

train_imp, test_imp, fill_values = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("fill values from train:", fill_values)

# ---------- tables for sections 1 to 3 ----------
rows = list(log)
rows.append({"step": "split and outlier flag: train", "rows": len(train), "missing": missing_cells(train)})
rows.append({"step": "split and outlier flag: test", "rows": len(test), "missing": missing_cells(test)})
rows.append({"step": "imputation: train", "rows": len(train_imp), "missing": missing_cells(train_imp)})
rows.append({"step": "imputation: test", "rows": len(test_imp), "missing": missing_cells(test_imp)})
log_table = pd.DataFrame(rows)

outlier_table = pd.DataFrame(
    [
        {"set": "train", "rows": len(train), "flagged_outliers": train_out},
        {"set": "test", "rows": len(test), "flagged_outliers": test_out},
    ]
)

fill_table = pd.DataFrame(
    [
        {"column": k, "fill_value": round(float(v), 4) if k != "weather" else v}
        for k, v in fill_values.items()
    ]
)

# ---------- merge tables and NumPy check (sections 4 and 5) ----------
merged = build_merged(train_imp)
raw_a = city_weather_table(merged)
raw_b = late_share_by_city(merged)
cities, weathers, pct_late, mean_matrix = numpy_tables(merged)

pandas_matrix = raw_a.pivot(index="city", columns="weather", values="mean_delivery").to_numpy()
diff_pct = float(np.abs(pct_late - raw_b["pct_over_60"].to_numpy()).max())
diff_matrix = float(np.abs(mean_matrix - pandas_matrix).max())
assert diff_pct < 1e-6 and diff_matrix < 1e-6, "NumPy and pandas disagree"
print("merged rows:", len(merged), "| max diff pct:", diff_pct, "| max diff matrix:", diff_matrix)

table_a = raw_a.round(4)
table_b = raw_b.round(4)
matrix_table = (
    pd.DataFrame(mean_matrix, index=cities, columns=weathers)
    .round(3)
    .reset_index()
    .rename(columns={"index": "city"})
)

# ---------- write the report ----------
os.makedirs("reports", exist_ok=True)
lines = []
lines.append("# Part A: data audit\n")
lines.append("## 1. Cleaning log\n")
lines.append(md_table(log_table) + "\n")
lines.append(f"Fences for order_value_inr (from the training set only): {round(low, 1)} to {round(high, 1)}.\n")
lines.append("## 2. Outlier flags (rows are flagged, not removed)\n")
lines.append(md_table(outlier_table) + "\n")
lines.append("## 3. Imputation values (medians and mode from the training set only)\n")
lines.append(md_table(fill_table) + "\n")
lines.append("## 4. Merge (restaurants and customers, no unmatched rows)\n")
lines.append(f"Merged training rows: {len(merged)}.\n")
lines.append("### 4a. Mean delivery time, orders and cancellation rate by city and weather\n")
lines.append(md_table(table_a) + "\n")
lines.append("### 4b. Percentage of orders over 60 minutes by city\n")
lines.append(md_table(table_b) + "\n")
lines.append("## 5. NumPy check (no row loops)\n")
lines.append("Mean delivery time matrix (rows = city, columns = weather):\n")
lines.append(md_table(matrix_table) + "\n")
lines.append(f"Maximum absolute difference from pandas: percentages {diff_pct}, matrix {diff_matrix}. Both are below 1e-6.\n")

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("wrote reports/partA_data_audit.md")