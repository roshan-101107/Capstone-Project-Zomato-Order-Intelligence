import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from xgboost import XGBRegressor

from src.modeling import eta_split, log_run, make_pipeline, rmse
from src.report import md_table

TARGET = "delivery_time_min"
train = pd.read_csv("data/train.csv")
X = train.drop(columns=[TARGET])
y = train[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()
cv = KFold(n_splits=5, shuffle=True, random_state=42)

tr, va = eta_split(train)
X_tr, y_tr = tr.drop(columns=[TARGET]), tr[TARGET]
X_va, y_va = va.drop(columns=[TARGET]), va[TARGET]

fragment = ["## 4. Tree ensembles (ETA validation split: 80/20 of the training set, seed 42)\n"]

# ---------- random forest with out-of-bag scoring ----------
rf_pipe = make_pipeline(
    RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                          n_jobs=-1, random_state=42),
    freq, linear=False,
)
rf_pipe.fit(X_tr, y_tr)
rf = rf_pipe.named_steps["model"]
oob_r2 = float(rf.oob_score_)
val_pred = rf_pipe.predict(X_va)
val_r2 = float(r2_score(y_va, val_pred))
rf_val = rmse(y_va, val_pred)
log_run("rf_oob", "RandomForest", {"n_estimators": 200, "min_samples_leaf": 10},
        "", "", rf_val, "oob scoring on the 80 percent part")
print("RF out-of-bag R2:", round(oob_r2, 4), "| validation R2:", round(val_r2, 4), "| val RMSE:", round(rf_val, 3))
fragment.append(f"Random forest (200 trees, min_samples_leaf 10): out-of-bag R-squared {oob_r2:.4f}, R-squared on the ETA validation split {val_r2:.4f}, validation RMSE {rf_val:.3f}.\n")

# ---------- importances ----------
fn = [n.split("__", 1)[1] for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
Xt_va = rf_pipe[:-1].transform(X_va)
imp = pd.Series(rf.feature_importances_, index=fn).sort_values(ascending=False)[:5]
perm = permutation_importance(rf, Xt_va, y_va, n_repeats=5, random_state=42, n_jobs=-1)
perm_top = pd.Series(perm.importances_mean, index=fn).sort_values(ascending=False)[:5]
print("impurity top 5:", list(imp.round(4).items()))
print("permutation top 5:", list(perm_top.round(4).items()))
imp_table = pd.DataFrame({
    "rank": range(1, 6),
    "impurity_feature": imp.index, "impurity": imp.round(4).values,
    "permutation_feature": perm_top.index, "permutation": perm_top.round(4).values,
})
fragment.append("Top five features of the random forest by two methods (permutation importance is measured on the validation split):\n")
fragment.append(md_table(imp_table) + "\n")

# ---------- XGBoost with early stopping on the validation split ----------
xgb_pipe = make_pipeline(XGBRegressor(), freq, linear=False)
pre = xgb_pipe[:-1]
Xt_tr = pre.fit_transform(X_tr, y_tr)
Xt_va2 = pre.transform(X_va)
xgb = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8,
                   colsample_bytree=0.8, early_stopping_rounds=50, random_state=42, n_jobs=-1)
xgb.fit(Xt_tr, y_tr, eval_set=[(Xt_va2, y_va)], verbose=False)
best_it = int(xgb.best_iteration)
xgb_val = rmse(y_va, xgb.predict(Xt_va2))
log_run("xgb_early_stop", "XGBRegressor",
        {"learning_rate": 0.05, "max_depth": 4, "best_iteration": best_it},
        "", "", xgb_val, "early stopping on the ETA validation split only")
print("XGBoost best iteration:", best_it, "| val RMSE:", round(xgb_val, 3))
fragment.append(f"XGBoost with early stopping (patience 50) on the same validation split: best iteration {best_it}, validation RMSE {xgb_val:.3f}.\n")


def log_top(search, prefix, model_name, k=3):
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(k)
    for i, (_, r) in enumerate(res.iterrows(), start=1):
        p = clone(search.estimator).set_params(**r["params"]).fit(X_tr, y_tr)
        v = rmse(y_va, p.predict(X_va))
        log_run(f"{prefix}_{i}", model_name, r["params"],
                float(-r["mean_test_score"]), float(r["std_test_score"]), v,
                f"{prefix} search, rank {i}")
    best = res.iloc[0]
    return float(-best["mean_test_score"]), best["params"]


# ---------- exhaustive grid search: random forest ----------
fragment.append("## 5. Tuning\n")
grid = {"model__min_samples_leaf": [5, 10, 20], "model__max_depth": [8, 12]}
gs = GridSearchCV(
    make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42), freq, False),
    grid, cv=cv, scoring="neg_root_mean_squared_error",
)
gs.fit(X, y)
rf_cv, rf_params = log_top(gs, "rf_grid", "RandomForest")
print("RF grid best CV RMSE:", round(rf_cv, 3), rf_params)
fragment.append(f"Grid search (random forest, 6 configurations, 5-fold CV): best CV RMSE {rf_cv:.3f} with {rf_params}.\n")

# ---------- randomised search: XGBoost ----------
dist = {
    "model__n_estimators": randint(100, 600),
    "model__max_depth": randint(2, 7),
    "model__learning_rate": uniform(0.02, 0.18),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": randint(1, 10),
}
rs = RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=42, n_jobs=-1), freq, False),
    dist, n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=42,
)
rs.fit(X, y)
xgb_cv, xgb_params = log_top(rs, "xgb_random", "XGBRegressor")
print("XGB random best CV RMSE:", round(xgb_cv, 3), xgb_params)
fragment.append(f"Randomised search (XGBoost, 20 sampled configurations, 5-fold CV, no early stopping inside the search): best CV RMSE {xgb_cv:.3f} with {xgb_params}.\n")

with open("reports/eta_part_B.md", "w", encoding="utf-8") as f:
    f.write("\n".join(fragment))
n_runs = len(pd.read_csv("experiments/experiment_log.csv"))
print("experiment log now has", n_runs, "runs; wrote reports/eta_part_B.md")