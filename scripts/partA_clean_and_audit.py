from src.cleaning import load_raw_orders, clean_orders, assert_clean

raw = load_raw_orders()
df, log = clean_orders(raw)

for row in log:
    print(row["step"], "| rows:", row["rows"], "| missing:", row["missing"])

assert_clean(df)
print("all assertions passed")
print("cleaned row count:", len(df))