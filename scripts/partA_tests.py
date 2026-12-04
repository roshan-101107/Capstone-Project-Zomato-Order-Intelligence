import pandas as pd
from src.analysis import (
    test_rain_vs_clear,
    test_city_means,
    test_payment_vs_cancel,
    confidence_interval_mean,
)

train_imp = pd.read_csv("data/train_imputed.csv")

print("TEST 1: rain vs clear")
res = test_rain_vs_clear(train_imp)
for key, value in res.items():
    print(key, ":", value)

print()
print("TEST 2: delivery time across cities")
res2 = test_city_means(train_imp, use_anova=res["both_normal"])
for key, value in res2.items():
    print(key, ":", value)

print()
print("TEST 3: payment mode vs cancelled")
res3 = test_payment_vs_cancel(train_imp)
print("observed:")
print(res3["observed"])
print("expected:")
print(res3["expected"])
for key in ["chi2", "dof", "p_value", "significant"]:
    print(key, ":", res3[key])


print()
print("TEST 4: 95% confidence interval for mean delivery time")
res4 = confidence_interval_mean(train_imp)
for key, value in res4.items():
    print(key, ":", value)