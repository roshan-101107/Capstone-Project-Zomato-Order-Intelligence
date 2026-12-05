import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.cls_modeling import TARGET, make_approach
from src.report import md_table

warnings.filterwarnings("ignore")

COST_FN, COST_FP = 120, 15
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()
best = json.load(open("experiments/cancel_best.json"))["best_approach"]
print("chosen approach:", best)


def cost_per_1000(y, pred):
    y = np.asarray(y)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


frag = ["## 6. Threshold chosen by business cost (training out-of-fold predictions only)\n"]
frag.append(f"A missed cancellation (false negative) costs INR {COST_FN}; an unnecessary flag (false positive) costs INR {COST_FP}. "
            "Cost per 1,000 orders = (120 x FN + 15 x FP) / orders x 1000.\n")

# ---------- out-of-fold probabilities and the sweep ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(make_approach(best, freq, y_tr), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y_tr, (oof >= t).astype(int)) for t in thresholds]})
sweep.to_csv("experiments/cancel_cost_sweep.csv", index=False)
best_t = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])
print("threshold sweep 0.05 to 0.95:", len(sweep), "values | chosen threshold:", best_t,
      "| training OOF cost per 1000:", round(sweep["cost_per_1000"].min(), 1))
coarse = sweep[(sweep["threshold"] * 100).round().astype(int) % 5 == 0].round(1)
frag.append("Cost per 1,000 orders on training out-of-fold predictions (every 0.05 shown; the full 0.01 sweep is in experiments/cancel_cost_sweep.csv):\n")
frag.append(md_table(coarse) + "\n")
frag.append(f"Chosen threshold (lowest cost): {best_t}.\n")

os.makedirs("models", exist_ok=True)
json.dump({"threshold": best_t, "cost_false_negative_inr": COST_FN, "cost_false_positive_inr": COST_FP,
           "chosen_on": "training out-of-fold predictions", "model": best},
          open("models/cancel_threshold.json", "w"), indent=1)

# ---------- fit on the whole training set and report the test set once ----------
pipe = make_approach(best, freq, y_tr).fit(X_tr, y_tr)
proba = pipe.predict_proba(X_te)[:, 1]
test_pr_auc = average_precision_score(y_te, proba)
rows = []
for label, t in [(f"chosen threshold {best_t}", best_t), ("default 0.5", 0.5)]:
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    rows.append({"threshold": label, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                 "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
                 "recall": round(tp / (tp + fn), 4),
                 "cost_per_1000": round(cost_per_1000(y_te, pred), 1)})
flag_none = cost_per_1000(y_te, np.zeros(len(y_te), dtype=int))
flag_all = cost_per_1000(y_te, np.ones(len(y_te), dtype=int))
test_table = pd.DataFrame(rows)
print("test PR-AUC:", round(test_pr_auc, 4))
print(test_table.to_string(index=False))
print("reference: flag nothing costs", round(flag_none, 1), "| flag everything costs", round(flag_all, 1), "per 1000")
frag.append(f"Test-set results (the threshold was fixed before looking at the test set); test PR-AUC {test_pr_auc:.4f}:\n")
frag.append(md_table(test_table) + "\n")
frag.append(f"For reference, flagging nothing costs {flag_none:.1f} and flagging every order costs {flag_all:.1f} per 1,000 orders.\n")

# ---------- SHAP ----------
shap_pipe = pipe if best == "e_xgboost_scale_pos_weight" else make_approach("e_xgboost_scale_pos_weight", freq, y_tr).fit(X_tr, y_tr)
Xt = np.asarray(shap_pipe[:-1].transform(X_te), dtype=float)
names = [n.split("__", 1)[1] for n in shap_pipe.named_steps["prep"].get_feature_names_out()]
model = shap_pipe.named_steps["model"]
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xt)
base = float(np.ravel(explainer.expected_value)[0])
margin = model.predict(Xt, output_margin=True)
risk = model.predict_proba(Xt)[:, 1]

top5 = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)[:5]
print("SHAP global top 5 (mean absolute SHAP):", list(top5.round(4).items()))
frag.append("## 7. SHAP explanation (TreeExplainer on the XGBoost model, test set)\n")
frag.append("Global importance, five features with the highest mean absolute SHAP value:\n")
frag.append(md_table(top5.round(4).reset_index().rename(columns={"index": "feature", 0: "mean_abs_shap"})) + "\n")

picks = {"highest predicted risk": int(np.argmax(risk)),
         "near the median": int(np.argmin(np.abs(risk - np.median(risk)))),
         "lowest predicted risk": int(np.argmin(risk))}
frag.append(f"Base value (log-odds): {base:.4f}. For each order, base value plus the sum of its SHAP values equals the raw margin to within 1e-4 (asserted).\n")
for label, i in picks.items():
    total = base + float(sv[i].sum())
    assert abs(total - float(margin[i])) < 1e-4, "SHAP additivity failed"
    order = np.argsort(-np.abs(sv[i]))[:3]
    contribs = [{"feature": names[j], "feature_value": round(float(Xt[i, j]), 3),
                 "shap": round(float(sv[i, j]), 4), "sign": "+" if sv[i, j] > 0 else "-"} for j in order]
    print(f"{label}: test row {i}, risk {risk[i]:.4f}, base {base:.4f}, sum {total:.5f}, margin {float(margin[i]):.5f} -> additivity OK")
    for c in contribs:
        print("   ", c)
    frag.append(f"### {label} (test row {i}, predicted risk {risk[i]:.4f})\n")
    frag.append(f"Base {base:.4f} + sum of SHAP {float(sv[i].sum()):.4f} = {total:.4f}; raw margin {float(margin[i]):.4f}.\n")
    frag.append(md_table(pd.DataFrame(contribs)) + "\n")

# ---------- save and verify the pipeline ----------
joblib.dump(pipe, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25, "model file too large"
loaded = joblib.load("models/cancel_pipeline.joblib")
five = X_te.head(5)
assert np.allclose(loaded.predict_proba(five), pipe.predict_proba(five)), "reloaded pipeline differs"
print("saved models/cancel_pipeline.joblib:", round(size_mb, 2), "MB and models/cancel_threshold.json")
frag.append(f"## 8. Saved artefacts\n\nmodels/cancel_pipeline.joblib ({size_mb:.2f} MB, build_features is its first step) and models/cancel_threshold.json (threshold {best_t}). Load model files only from sources you trust.\n")

# ---------- assemble the Stage 2 report ----------
leak = pd.DataFrame([
    {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the order outcome; leaks the label (see leakage demo)"},
    {"column": "delivery_time_min", "decision": "excluded", "reason": "only known after delivery or cancellation"},
    {"column": "prep_time_min", "decision": "excluded", "reason": "this order's actual kitchen time is not known at order time; the restaurant's usual avg_prep_min is used"},
    {"column": "rider_load", "decision": "kept", "reason": "known when the rider is assigned"},
    {"column": "order_id, customer_id, is_value_outlier, cancelled", "decision": "excluded", "reason": "identifiers, a helper flag and the target"},
])
parts = ["# Part B, Stage 2: cancellation-risk classifier\n"]
with open("reports/cancel_part_A.md", "r", encoding="utf-8") as f:
    part_a = f.read()
head, rest = part_a.split("## 2. Leakage demonstration", 1)
parts.append(head)
parts.append("## 2. Leakage demonstration" + rest.split("## 3.", 1)[0])
parts.append("Additions to the leakage register:\n")
parts.append(md_table(leak) + "\n")
parts.append("## 3." + rest.split("## 3.", 1)[1])
parts.append("\n".join(frag))
if os.path.exists("docs/partB_cancel_notes.md"):
    with open("docs/partB_cancel_notes.md", "r", encoding="utf-8") as f:
        parts.append("\n## 9. My interpretation\n\n" + f.read() + "\n")
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("wrote reports/partB_cancel_risk.md")