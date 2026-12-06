import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.report import md_table

orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_all = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = truth_all & set(orders["order_id"])
print("orders used:", len(orders), "| planted anomalies in truth file:", len(truth_all),
      "| still present after cleaning:", len(truth))

COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X = orders[COLS].fillna(orders[COLS].median())
value = X["order_value_inr"]


def score(method, flagged_mask):
    ids = set(orders.loc[flagged_mask, "order_id"])
    tp = len(ids & truth)
    precision = tp / len(ids) if ids else 0.0
    recall = tp / len(truth)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"method": method, "flagged": len(ids), "true_positives": tp,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


z = (value - value.mean()) / value.std()
q1, q3 = value.quantile(0.25), value.quantile(0.75)
iqr = q3 - q1
iso = IsolationForest(contamination=0.01, random_state=42).fit_predict(X) == -1

main = pd.DataFrame([
    score("z-score (abs z > 3)", (z.abs() > 3).to_numpy()),
    score("IQR rule (1.5 x IQR fences)", ((value < q1 - 1.5 * iqr) | (value > q3 + 1.5 * iqr)).to_numpy()),
    score("isolation forest (contamination 0.01)", iso),
])
print(main.to_string(index=False))

sens = pd.DataFrame([
    score(f"isolation forest (contamination {c})",
          IsolationForest(contamination=c, random_state=42).fit_predict(X) == -1)
    for c in (0.005, 0.01, 0.02)
])
print(sens.to_string(index=False))
print("skewness of order_value_inr (cleaned orders):", round(float(value.skew()), 3))

frag = ["## 4. Anomaly detection (cleaned training and test orders together, median imputation)\n"]
frag.append(f"{len(truth)} of the {len(truth_all)} planted anomalies are present in the cleaned orders; recall is measured against those {len(truth)}.\n")
frag.append(md_table(main) + "\n")
frag.append("## 5. Isolation-forest sensitivity\n")
frag.append(md_table(sens) + "\n")
frag.append(f"Skewness of order_value_inr on these orders: {float(value.skew()):.3f}.\n")
with open("reports/partC_anom.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partC_anom.md")