import pandas as pd

from src.cleaning import load_raw_orders
from src.analysis import (
    build_merged,
    skewness_table,
    top_correlations,
    data_quality_table,
    test_rain_vs_clear,
    test_city_means,
    test_payment_vs_cancel,
    confidence_interval_mean,
)
from src.report import md_table

REPORT = "reports/partA_data_audit.md"

# ---------- compute everything from the training set ----------
train_imp = pd.read_csv("data/train_imputed.csv")
merged = build_merged(train_imp)
raw = load_raw_orders()

skew = skewness_table(merged).round(4)
corr = top_correlations(merged).round(4)
quality = data_quality_table(raw)

t1 = test_rain_vs_clear(train_imp)
t2 = test_city_means(train_imp, use_anova=t1["both_normal"])
t3 = test_payment_vs_cancel(train_imp)
ci = confidence_interval_mean(train_imp)

print("skew table, correlations, quality table and four tests computed")

# ---------- keep sections 1 to 5 of the existing report ----------
with open(REPORT, "r", encoding="utf-8") as f:
    text = f.read()
head = text.split("## 6.")[0].rstrip() + "\n"

# ---------- build sections 6 to 9 ----------
lines = []
lines.append("\n## 6. Exploratory analysis (training set only)\n")
lines.append("### 6a. Skewness before and after a log transform\n")
lines.append(md_table(skew) + "\n")
lines.append("### 6b. The three features most correlated with delivery_time_min\n")
lines.append(md_table(corr) + "\n")

lines.append("## 7. Data-quality table\n")
lines.append(md_table(quality) + "\n")
lines.append("Note: the consistency total adds three defect counts that can overlap, so it is not a count of distinct rows.\n")

lines.append("## 8. Hypothesis tests (training set only, significance level 0.05)\n")

lines.append("### Test 1: delivery time, rain vs clear\n")
lines.append("- H0: mean delivery time is the same in clear and rainy weather.")
lines.append("- H1: mean delivery time differs between clear and rainy weather.")
lines.append(f"- Shapiro-Wilk p-values on 500-row samples: clear {t1['shapiro_p_clear']:.3g}, rain {t1['shapiro_p_rain']:.3g}. Both normal: {t1['both_normal']}.")
lines.append(f"- Test used: {t1['test_used']}.")
lines.append(f"- Test statistic: {t1['statistic']:.4f}.")
lines.append(f"- p-value: {t1['p_value']:.3g}.")
lines.append(f"- Sample means: clear {t1['mean_clear']:.2f} min, rain {t1['mean_rain']:.2f} min.")
lines.append(f"- Significant at 0.05: {t1['significant']}.\n")

lines.append("### Test 2: delivery time across the five cities\n")
lines.append("- H0: mean delivery time is the same in all five cities.")
lines.append("- H1: at least one city has a different mean delivery time.")
lines.append(f"- Test used: {t2['test_used']}.")
lines.append(f"- Test statistic: {t2['statistic']:.4f}.")
lines.append(f"- p-value: {t2['p_value']:.3g}.")
lines.append(f"- City means: {t2['city_means']}.")
lines.append(f"- Significant at 0.05: {t2['significant']}.\n")

lines.append("### Test 3: payment mode and cancellation (chi-square test of independence)\n")
lines.append("- H0: payment mode and cancellation are independent.")
lines.append("- H1: payment mode and cancellation are associated.\n")
lines.append("Observed frequencies:\n")
lines.append(md_table(t3["observed"].reset_index()) + "\n")
lines.append("Expected frequencies under independence:\n")
lines.append(md_table(t3["expected"].reset_index()) + "\n")
lines.append(f"- Test statistic (chi-square): {t3['chi2']:.4f} with {t3['dof']} degrees of freedom.")
lines.append(f"- p-value: {t3['p_value']:.3g}.")
lines.append(f"- Significant at 0.05: {t3['significant']}.\n")

lines.append("### Test 4: 95 percent confidence interval for mean delivery time\n")
lines.append(f"- n = {ci['n']}, mean = {ci['mean']:.4f}, standard deviation = {ci['std']:.4f}.")
lines.append(f"- Margin = 1.96 x s / sqrt(n) = {ci['margin']:.4f}.")
lines.append(f"- 95 percent interval: {ci['ci_low']:.4f} to {ci['ci_high']:.4f} minutes.\n")

with open("docs/partA_my_notes.md", "r", encoding="utf-8") as f:
    my_notes = f.read()

with open(REPORT, "w", encoding="utf-8") as f:
    f.write(head + "\n".join(lines) + "\n## 9. My interpretation\n\n" + my_notes + "\n")
print("wrote sections 6 to 9 into", REPORT)