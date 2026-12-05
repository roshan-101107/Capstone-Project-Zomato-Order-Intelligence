import json
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text

from src.cls_modeling import APPROACHES, TARGET, make_approach, make_cls_pipeline
from src.modeling import NUMERIC
from src.report import md_table

warnings.filterwarnings("ignore")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()
frag = []

# ---------- task 9: framing and imbalance ----------
counts = pd.DataFrame({
    "set": ["train", "test"],
    "not_cancelled (0)": [int((y_tr == 0).sum()), int((y_te == 0).sum())],
    "cancelled (1)": [int((y_tr == 1).sum()), int((y_te == 1).sum())],
    "positive_rate": [round(float(y_tr.mean()), 4), round(float(y_te.mean()), 4)],
})
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
dummy_acc = accuracy_score(y_te, dummy.predict(X_te))
noskill = float(y_te.mean())
print(counts.to_string(index=False))
print("never-cancelled dummy accuracy (test):", round(dummy_acc, 4), "| no-skill PR-AUC:", round(noskill, 4))
frag.append("## 1. Framing and imbalance\n")
frag.append("Positive class: cancelled = 1.\n")
frag.append(md_table(counts) + "\n")
frag.append(f"Accuracy of a 'never cancelled' dummy on the test set: {dummy_acc:.4f}. Precision-recall AUC of a no-skill classifier (equal to the positive rate): {noskill:.4f}.\n")

# ---------- task 10: leakage demonstration ----------
leaky = make_cls_pipeline(LogisticRegression(max_iter=1000), freq, True,
                          numeric=NUMERIC + ["refund_issued", "delivery_time_min"])
leaky.fit(X_tr, y_tr)
leak_auc = roc_auc_score(y_te, leaky.predict_proba(X_te)[:, 1])
print("LEAKY logistic regression test ROC-AUC (with refund_issued and delivery_time_min):", round(leak_auc, 4))
frag.append("## 2. Leakage demonstration\n")
frag.append(f"A logistic regression that was given refund_issued and delivery_time_min reaches a test ROC-AUC of {leak_auc:.4f} (reporting figure only). "
            "These columns are recorded after the order outcome, so they are not available at order time and are removed from everything that follows.\n")

# ---------- task 11: logistic regression, default and class-weighted ----------
rows, probas = [], {}


def evaluate(pipe, label):
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    assert np.isclose(prec, precision_score(y_te, pred, zero_division=0)), "precision mismatch"
    assert np.isclose(rec, recall_score(y_te, pred)), "recall mismatch"
    assert np.isclose(f1, f1_score(y_te, pred)), "F1 mismatch"
    print(f"{label}: TN {tn} FP {fp} FN {fn} TP {tp} | precision {prec:.3f} recall {rec:.3f} F1 {f1:.3f} (hand values equal library values)")
    rows.append({"model": label, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                 "precision": round(prec, 4), "recall": round(rec, 4), "F1": round(f1, 4)})
    probas[label] = proba


evaluate(make_cls_pipeline(LogisticRegression(max_iter=1000), freq, True), "logistic default (threshold 0.5)")
evaluate(make_cls_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, True),
         "logistic class weights (threshold 0.5)")
frag.append("## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)\n")
frag.append(md_table(pd.DataFrame(rows)) + "\n")
frag.append("Precision, recall and F1 were also computed by hand from the confusion-matrix cells and asserted equal to the library values.\n")

p = probas["logistic default (threshold 0.5)"]
top5 = np.argsort(-p)[:5]
five = pd.DataFrame({
    "test_row": top5,
    "predicted_probability": np.round(p[top5], 4),
    "predicted_class_at_0.5": (p[top5] >= 0.5).astype(int),
    "actual": y_te.to_numpy()[top5],
})
print(five.to_string(index=False))
frag.append("The five test orders with the highest predicted probability, class prediction against probability:\n")
frag.append(md_table(five) + "\n")

# ---------- task 12: five approaches, same stratified folds ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
res_rows = []
for name in APPROACHES:
    r = cross_validate(make_approach(name, freq, y_tr), X_tr, y_tr, cv=cv, scoring=scoring)
    res_rows.append({
        "approach": name,
        "precision": round(r["test_precision"].mean(), 4),
        "recall": round(r["test_recall"].mean(), 4),
        "f1": round(r["test_f1"].mean(), 4),
        "pr_auc": round(r["test_pr_auc"].mean(), 4),
        "pr_auc_fold_std": round(r["test_pr_auc"].std(), 4),
        "roc_auc": round(r["test_roc_auc"].mean(), 4),
    })
    print(res_rows[-1])
cv_table = pd.DataFrame(res_rows)
cv_table.to_csv("experiments/cancel_cv_results.csv", index=False)
ranked = cv_table.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best = ranked.loc[0, "approach"]
gap = ranked.loc[0, "pr_auc"] - ranked.loc[1, "pr_auc"]
near_tie = gap < ranked.loc[0, "pr_auc_fold_std"]
json.dump({"best_approach": best}, open("experiments/cancel_best.json", "w"))
print("BEST by mean CV PR-AUC:", best, "| runner-up:", ranked.loc[1, "approach"],
      "| gap:", round(gap, 4), "| fold std:", ranked.loc[0, "pr_auc_fold_std"], "| near tie:", near_tie)
frag.append("## 4. Five approaches, stratified 5-fold cross-validation on the training set (same folds, random_state 42)\n")
frag.append("SMOTE is applied only inside each training fold through an imblearn Pipeline; the validation fold and the test set are never oversampled.\n")
frag.append(md_table(cv_table) + "\n")
frag.append(f"Best by mean cross-validated PR-AUC: {best}. Gap to the runner-up ({ranked.loc[1, 'approach']}): {gap:.4f}, against a fold standard deviation of {ranked.loc[0, 'pr_auc_fold_std']:.4f}. "
            + ("This is a near-tie (gap below one fold standard deviation); the stated criterion still decides.\n" if near_tie else "The gap exceeds one fold standard deviation.\n"))

# ---------- task 13: decision tree and pruning ----------



def tree_pipe(**kw):
    return make_cls_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42, **kw), freq, False)


full = tree_pipe().fit(X_tr, y_tr)
pruned = tree_pipe(max_depth=4, min_samples_leaf=40).fit(X_tr, y_tr)
tree_rows = []
for label, pipe in [("unpruned", full), ("pruned (max_depth 4, min_samples_leaf 40)", pruned)]:
    tr_ap = average_precision_score(y_tr, pipe.predict_proba(X_tr)[:, 1])
    te_ap = average_precision_score(y_te, pipe.predict_proba(X_te)[:, 1])
    tree_rows.append({"tree": label, "train_pr_auc": round(tr_ap, 4), "test_pr_auc": round(te_ap, 4),
                      "gap": round(tr_ap - te_ap, 4)})
tree_table = pd.DataFrame(tree_rows)
print(tree_table.to_string(index=False))

p1 = float(y_tr.mean())
root_gini = 1 - p1 ** 2 - (1 - p1) ** 2
lib_gini = float(pruned.named_steps["model"].tree_.impurity[0])
assert abs(root_gini - lib_gini) < 1e-9, "root Gini mismatch"
print("root Gini by hand:", round(root_gini, 8), "| library:", round(lib_gini, 8), "| assertion passed")

fn = [n.split("__", 1)[1] for n in pruned.named_steps["prep"].get_feature_names_out()]
rules = export_text(pruned.named_steps["model"], feature_names=fn, max_depth=4)
frag.append("## 5. Decision tree and pruning (Gini criterion)\n")
frag.append(md_table(tree_table) + "\n")
frag.append(f"Root Gini impurity by hand (1 - sum of squared class proportions) = {root_gini:.8f}; library value {lib_gini:.8f}; assertion passed (difference below 1e-9).\n")
frag.append("Rules of the pruned tree (depth at most 4):\n")
frag.append("```\n" + rules + "\n```\n")

with open("reports/cancel_part_A.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/cancel_part_A.md, experiments/cancel_cv_results.csv, experiments/cancel_best.json")