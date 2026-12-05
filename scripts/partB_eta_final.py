import hashlib
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.modeling import LOG_PATH, log_run, make_pipeline, rmse
from src.report import md_table

TARGET = "delivery_time_min"
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()


def num(v):
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            return float(v)
    return v


def build(name, params):
    p = {k.replace("model__", ""): num(v) for k, v in params.items()}
    if name == "LinearRegression":
        return make_pipeline(LinearRegression(), freq, True)
    if name == "Ridge":
        return make_pipeline(Ridge(**p), freq, True)
    if name == "Lasso":
        return make_pipeline(Lasso(max_iter=20000, **p), freq, True)
    if name == "ElasticNet":
        return make_pipeline(ElasticNet(l1_ratio=0.5, max_iter=20000, **p), freq, True)
    if name == "KNeighborsRegressor":
        return make_pipeline(KNeighborsRegressor(**p), freq, False)
    if name == "RandomForest":
        return make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42, **p), freq, False)
    if name == "XGBRegressor":
        return make_pipeline(XGBRegressor(random_state=42, n_jobs=-1, **p), freq, False)
    raise ValueError(name)


# ---------- choose the final configuration by cross-validated RMSE only ----------
import json
log = pd.read_csv(LOG_PATH)
cands = log[pd.to_numeric(log["cv_rmse_mean"], errors="coerce").notna()].copy()
cands["cv_rmse_mean"] = cands["cv_rmse_mean"].astype(float)
best = cands.sort_values("cv_rmse_mean").iloc[0]
params = json.loads(best["params_json"])
print("chosen run:", best["run_id"], "|", best["model"], "| CV RMSE:", round(best["cv_rmse_mean"], 4))
print("candidates ranked by CV RMSE:")
print(cands.sort_values("cv_rmse_mean")[["run_id", "model", "cv_rmse_mean"]].head(6).to_string(index=False))

# ---------- refit on the whole training set, evaluate on test ONCE ----------
pipe = build(best["model"], params)
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
t_rmse = rmse(y_te, pred)
t_mae = float(mean_absolute_error(y_te, pred))
t_r2 = float(r2_score(y_te, pred))
log_run("FINAL", best["model"], params, float(best["cv_rmse_mean"]), float(best["cv_rmse_std"]),
        float(best["val_rmse"]), f"chosen run {best['run_id']}; refit on whole training set",
        test={"rmse": t_rmse, "mae": t_mae, "r2": t_r2})

baseline_value = y_tr.mean()
baseline_rmse = rmse(y_te, np.full(len(y_te), baseline_value))
improvement = 100 * (1 - t_rmse / baseline_rmse)
print("FINAL test RMSE:", round(t_rmse, 3), "| MAE:", round(t_mae, 3), "| R2:", round(t_r2, 4))
print("baseline RMSE:", round(baseline_rmse, 3), "| improvement:", round(improvement, 1), "%")
assert improvement >= 30, "30 percent target not met"

# ---------- residual and segment analysis ----------
resid = y_te.to_numpy() - pred
print("residual mean:", round(resid.mean(), 3), "| residual std:", round(resid.std(ddof=1), 3))

seg = pd.DataFrame({"city": test["city"], "dist": test["distance_km"], "y": y_te, "p": pred})
by_city = (seg.groupby("city").apply(lambda g: pd.Series({"orders": len(g), "rmse": rmse(g["y"], g["p"])}), include_groups=False)
           .round(3).reset_index())
seg["band"] = pd.cut(seg["dist"], bins=[0, 2, 5, np.inf], labels=["short (<=2 km)", "medium (2-5 km)", "long (>5 km)"])
rows = []
for label in seg["band"].cat.categories:
    g = seg[seg["band"] == label]
    rows.append({"segment": label, "orders": len(g), "rmse": round(rmse(g["y"], g["p"]), 3),
                 "residual_std": round(float((g["y"] - g["p"]).std(ddof=1)), 3)})
g = seg[seg["dist"].isna()]
rows.append({"segment": "distance missing", "orders": len(g), "rmse": round(rmse(g["y"], g["p"]), 3),
             "residual_std": round(float((g["y"] - g["p"]).std(ddof=1)), 3)})
by_band = pd.DataFrame(rows)
print(by_city.to_string(index=False))
print(by_band.to_string(index=False))

# ---------- save and verify the pipeline ----------
os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
with open("models/eta_pipeline.joblib", "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
assert size_mb < 25, "model file too large"
loaded = joblib.load("models/eta_pipeline.joblib")
five = X_te.head(5)
assert np.allclose(loaded.predict(five), pipe.predict(five)), "reloaded pipeline differs"
print("saved models/eta_pipeline.joblib:", round(size_mb, 2), "MB | sha256:", sha)
print("reloaded pipeline predicts 5 test rows:", np.round(loaded.predict(five), 2))

# ---------- assemble the Stage 1 report ----------
leak = pd.DataFrame([
    {"column": "order_id", "decision": "excluded", "reason": "identifier, carries no information about this order's delay"},
    {"column": "customer_id", "decision": "excluded", "reason": "identifier; customer attributes are not used for ETA"},
    {"column": "restaurant_id", "decision": "replaced", "reason": "turned into restaurant_freq and joined restaurant attributes"},
    {"column": "order_ts", "decision": "replaced", "reason": "turned into hour, peak flag, hour_sin and hour_cos"},
    {"column": "delivery_time_min", "decision": "excluded", "reason": "this is the target"},
    {"column": "cancelled", "decision": "excluded", "reason": "outcome of the order, unknown when the estimate is shown"},
    {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the order outcome (leaky by construction)"},
    {"column": "prep_time_min", "decision": "excluded", "reason": "this order's actual kitchen time is only known after cooking; the restaurant's usual avg_prep_min is used instead"},
    {"column": "rider_load", "decision": "kept", "reason": "known when the rider is assigned, before the estimate is shown"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "helper flag from Part A, not an order-time fact"},
])

parts = ["# Part B, Stage 1: delivery-time (ETA) model\n"]
parts.append("## 0. Problem framing\n")
parts.append("Target: delivery_time_min (minutes). Problem type: regression. Success metric: RMSE in minutes. "
             f"Baseline: predict the training-set mean ({baseline_value:.3f} min) for every order; its test RMSE is {baseline_rmse:.3f}. "
             f"Success criterion: final test RMSE at most {0.7 * baseline_rmse:.3f} (a 30 percent reduction).\n")
parts.append("## 1. Features and leakage register\n")
parts.append("build_features is the first step of every pipeline (FunctionTransformer with freq_counts). The restaurant counts use no target, so they are computed once on the whole training set. "
             "Linear-family models use OneHotEncoder(drop='first'); tree models keep the full encoding. All imputation, scaling and encoding are fitted on training data only.\n")
parts.append(md_table(leak) + "\n")
for name in ["reports/eta_part_A.md", "reports/eta_part_B.md"]:
    with open(name, "r", encoding="utf-8") as f:
        parts.append(f.read() + "\n")
parts.append("## 6. Final model and test result\n")
parts.append(f"Chosen by the lowest cross-validated RMSE: run {best['run_id']} ({best['model']}), CV RMSE {best['cv_rmse_mean']:.3f}. "
             "It was refitted on the whole training set and evaluated once on the test set.\n")
parts.append(md_table(pd.DataFrame([{
    "model": best["model"], "test_rmse": round(t_rmse, 3), "test_mae": round(t_mae, 3), "test_r2": round(t_r2, 4),
    "baseline_rmse": round(baseline_rmse, 3), "improvement_pct": round(improvement, 1)}])) + "\n")
parts.append(f"The 30 percent target ({0.7 * baseline_rmse:.3f}) is met: {t_rmse < 0.7 * baseline_rmse}.\n")
parts.append("## 7. Residual and segment analysis (test set)\n")
parts.append(f"Residual (actual minus predicted): mean {resid.mean():.3f}, standard deviation {resid.std(ddof=1):.3f}.\n")
parts.append("RMSE by city:\n")
parts.append(md_table(by_city) + "\n")
parts.append("RMSE by distance band (cut points 2 km and 5 km; orders with missing distance are a separate row):\n")
parts.append(md_table(by_band) + "\n")
parts.append("## 8. Saved artefact\n")
parts.append(f"models/eta_pipeline.joblib, {size_mb:.2f} MB, SHA-256 {sha}. A model file must never be loaded from an untrusted source, because loading a pickle can run arbitrary code.\n")
if os.path.exists("docs/partB_eta_notes.md"):
    with open("docs/partB_eta_notes.md", "r", encoding="utf-8") as f:
        parts.append("## 9. My interpretation\n\n" + f.read() + "\n")

with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("wrote reports/partB_eta_model.md")