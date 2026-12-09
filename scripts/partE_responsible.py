import json

import joblib
import numpy as np
import pandas as pd

from src.features import build_features  # noqa: F401  (needed to load the pipeline)
from src.report import md_table

MESSAGE_COST = 5      # assumption: the brief gives no cost for an automated message; change it if you disagree
CALL_COST = 15        # from the brief: a proactive confirmation call to a customer whose order would have been completed

test = pd.read_csv("data/test.csv")
threshold = float(json.load(open("models/cancel_threshold.json"))["threshold"])
proba = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
flag = (proba >= threshold).astype(int)
y = test["cancelled"].to_numpy()

# ---------- (i) fairness by city ----------
rows = []
for city in sorted(test["city"].unique()):
    m = (test["city"] == city).to_numpy()
    tp = int(((flag == 1) & (y == 1) & m).sum())
    fp = int(((flag == 1) & (y == 0) & m).sum())
    pos, neg, flagged = int(((y == 1) & m).sum()), int(((y == 0) & m).sum()), int(((flag == 1) & m).sum())
    rows.append({"city": city, "orders": int(m.sum()), "positives": pos,
                 "selection_rate": round(flagged / m.sum(), 4),
                 "true_positive_rate": round(tp / pos, 4) if pos else 0.0,
                 "false_positive_rate": round(fp / neg, 4) if neg else 0.0,
                 "precision": round(tp / flagged, 4) if flagged else 0.0})
fair = pd.DataFrame(rows)
sel, tpr = fair["selection_rate"], fair["true_positive_rate"]
dpd, eod = float(sel.max() - sel.min()), float(tpr.max() - tpr.min())
ratio = float(sel.min() / sel.max())
print(fair.to_string(index=False))
print(f"demographic parity difference {dpd:.4f} | equal-opportunity difference {eod:.4f} | selection ratio {ratio:.4f}"
      f" ({'FLAGGED, below 0.80' if ratio < 0.80 else 'above 0.80'})")

# ---------- (ii) privacy classification of every column of every data file ----------
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
P = [
 ("restaurants.csv", "restaurant_id", N, "identifies a business, not a person", "keep"),
 ("restaurants.csv", "cuisine", N, "business attribute", "keep"),
 ("restaurants.csv", "rating", N, "business attribute", "keep"),
 ("restaurants.csv", "avg_prep_min", N, "business attribute", "keep"),
 ("restaurants.csv", "price_tier", N, "business attribute", "keep"),
 ("customers.csv", "customer_id", D, "points to exactly one person", "pseudonymise before sharing; never in logs"),
 ("customers.csv", "city", Q, "combined with behaviour it narrows a person down", "keep; generalise if published"),
 ("customers.csv", "monthly_orders", Q, "behavioural profile", "keep for analysis only"),
 ("customers.csv", "avg_order_value_inr", Q, "behavioural profile", "keep for analysis only"),
 ("customers.csv", "promo_share", Q, "behavioural profile", "keep for analysis only"),
 ("customers.csv", "late_night_share", Q, "behavioural profile, can reveal habits", "keep for analysis only"),
 ("orders.csv", "order_id", D, "links to one person's order", "pseudonymise before sharing; never in logs"),
 ("orders.csv", "customer_id", D, "points to exactly one person", "pseudonymise before sharing; never in logs"),
 ("orders.csv", "restaurant_id", Q, "with time and city it can single out an order", "keep; do not log with other fields"),
 ("orders.csv", "order_ts", Q, "exact time plus place can single out an order", "keep for analysis; not in logs"),
 ("orders.csv", "city", Q, "location proxy", "keep"),
 ("orders.csv", "items", N, "basket size", "keep"),
 ("orders.csv", "order_value_inr", Q, "extreme baskets are unique", "keep; not in logs"),
 ("orders.csv", "distance_km", Q, "proxy for the home location", "keep; not in logs"),
 ("orders.csv", "prep_time_min", N, "kitchen attribute", "keep"),
 ("orders.csv", "rider_load", N, "operational attribute", "keep"),
 ("orders.csv", "weather", N, "environment", "keep"),
 ("orders.csv", "payment_mode", N, "category with few values", "keep"),
 ("orders.csv", "promo_used", N, "binary flag", "keep"),
 ("orders.csv", "delivery_time_min", N, "outcome", "keep"),
 ("orders.csv", "cancelled", N, "outcome", "keep"),
 ("orders.csv", "refund_issued", N, "outcome", "keep"),
 ("anomaly_truth.csv", "order_id", D, "links to one person's order", "use only for scoring detectors"),
 ("interactions.csv", "user_id", D, "pseudonymous panel id, re-linkable to a taste profile", "pseudonymise before sharing"),
 ("interactions.csv", "restaurant_id", N, "identifies a business", "keep"),
 ("interactions.csv", "rating", Q, "combined with user_id it reveals taste", "keep with the id pseudonymised"),
 ("tickets.csv", "ticket_id", D, "record id of a person's complaint", "pseudonymise before sharing"),
 ("tickets.csv", "text", D, "free text can hold names, phone numbers and addresses", "mask personal data before storing or sharing"),
 ("tickets.csv", "category", N, "label", "keep"),
 ("help_center.json", "doc_id", N, "policy identifier", "keep"),
 ("help_center.json", "text", N, "public policy text", "keep"),
 ("golden_set.json", "question", N, "test question written for this exercise", "keep"),
 ("golden_set.json", "expected_doc_id", N, "policy identifier", "keep"),
]
priv = pd.DataFrame(P, columns=["file", "column or key", "classification", "reason", "decision"])
print(priv["classification"].value_counts().to_string())

# ---------- (iv) human-oversight bands from the Stage 2 cost sweep ----------
sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
min_cost = float(sweep["cost_per_1000"].min())
t_low = float(sweep.loc[sweep["cost_per_1000"] <= 1.10 * min_cost, "threshold"].min())
bands = [("low risk (p below %.2f)" % t_low, proba < t_low, "no action", 0),
         ("medium risk (%.2f to below %.2f)" % (t_low, threshold), (proba >= t_low) & (proba < threshold),
          "proactive confirmation message (automated)", MESSAGE_COST),
         ("high risk (%.2f and above)" % threshold, proba >= threshold, "human support call", CALL_COST)]
brow = []
for name, mask, action, unit in bands:
    n = int(mask.sum())
    brow.append({"band": name, "action": action, "orders_per_1000": round(n / len(test) * 1000, 1),
                 "cancellations_per_1000_in_band": round(float(y[mask].sum()) / len(test) * 1000, 1),
                 "action_cost_per_1000_inr": round(n / len(test) * 1000 * unit, 1)})
over = pd.DataFrame(brow)
print(over.to_string(index=False))

with open("reports/partE_c_responsible.md", "w", encoding="utf-8") as f:
    f.write("## Responsible AI\n\n### (i) Fairness by city (test set, at the chosen threshold %s)\n\n" % threshold)
    f.write(md_table(fair) + "\n\n")
    f.write(f"Demographic parity difference (largest minus smallest selection rate): {dpd:.4f}. "
            f"Equal-opportunity difference (largest minus smallest true-positive rate): {eod:.4f}. "
            f"Selection ratio (lowest divided by highest selection rate): {ratio:.4f} "
            f"({'below 0.80, flagged' if ratio < 0.80 else 'not below 0.80, not flagged'}).\n\n")
    f.write("### (ii) Privacy classification of every column and key of the generated data files\n\n" + md_table(priv) + "\n\n")
    f.write("Pseudonymisation replaces identifiers with a token while a mapping that can re-identify the person still exists somewhere. "
            "Anonymisation removes identifiers irreversibly, so nobody can re-identify the person.\n\n")
    f.write("### (iv) Human oversight\n\n"
            f"Band edges come from the Stage 2 cost sweep: the upper edge is the cost-optimal threshold {threshold}; the lower edge {t_low:.2f} is the lowest threshold whose "
            f"training out-of-fold cost is within 10 percent of the minimum. A call costs INR {CALL_COST} (from the brief); an automated message is assumed to cost INR {MESSAGE_COST} (an assumption, the brief gives no figure).\n\n")
    f.write(md_table(over) + "\n")
print("wrote reports/partE_c_responsible.md")