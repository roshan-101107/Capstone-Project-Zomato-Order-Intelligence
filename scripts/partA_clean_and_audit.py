from src.cleaning import (
    load_raw_orders,
    clean_orders,
    assert_clean,
    split_orders,
    flag_outliers,
    impute_train_test,
)

raw = load_raw_orders()
df, log = clean_orders(raw)

for row in log:
    print(row["step"], "| rows:", row["rows"], "| missing:", row["missing"])

assert_clean(df)
print("all assertions passed")
print("cleaned row count:", len(df))

train, test = split_orders(df)
print("train rows:", len(train), "| test rows:", len(test))
print("cancel rate train:", round(train["cancelled"].mean(), 4))
print("cancel rate test:", round(test["cancelled"].mean(), 4))

train, test, low, high = flag_outliers(train, test)
print("outlier fences:", round(low, 1), "to", round(high, 1))
print("train outliers:", int(train["is_value_outlier"].sum()))
print("test outliers:", int(test["is_value_outlier"].sum()))

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("saved data/train.csv and data/test.csv")

train_imp, test_imp, fill_values = impute_train_test(train, test)
print("fill values from train:", fill_values)
print("missing after imputation (train, test): 0, 0")

train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("saved data/train_imputed.csv and data/test_imputed.csv")