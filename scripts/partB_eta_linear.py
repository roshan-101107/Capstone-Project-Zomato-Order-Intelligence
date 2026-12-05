import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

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


def cv_rmse(pipe):
    s = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    return float(s.mean()), float(s.std())


def val_rmse(pipe):
    fitted = clone(pipe).fit(X_tr, y_tr)
    return rmse(y_va, fitted.predict(X_va))


def feature_names(pipe):
    names = pipe.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in names]


fragment = ["## 2. Linear and distance-based models\n"]

# ---------- linear regression ----------
pipe = make_pipeline(LinearRegression(), freq, linear=True)
m, s = cv_rmse(pipe)
v = val_rmse(pipe)
log_run("linreg", "LinearRegression", {}, m, s, v, "drop=first encoding")
print("linear regression: cv", round(m, 3), "+/-", round(s, 3), "| val", round(v, 3))

pipe.fit(X, y)
coefs = pd.Series(pipe.named_steps["model"].coef_, index=feature_names(pipe))
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:3].round(3)
print("top 3 coefficients (by absolute value):")
print(top3)
top3_table = top3.reset_index()
top3_table.columns = ["feature", "coefficient"]
fragment.append(f"Linear regression: CV RMSE {m:.3f} (std {s:.3f}), validation RMSE {v:.3f}.\n")
fragment.append("Three largest coefficients (numeric features are standardised, so a numeric coefficient is minutes per one standard deviation; a dummy is the difference from its baseline category):\n")
fragment.append(md_table(top3_table) + "\n")
fragment.append("Baseline categories (first alphabetically, dropped by drop='first'): city Bengaluru, weather clear, payment_mode card, cuisine Biryani, distance_band 0-2km.\n")

# ---------- kNN ----------
rows = []
for k in range(3, 32, 2):
    p = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, linear=False)
    mk, sk = cv_rmse(p)
    rows.append({"k": k, "cv_rmse_mean": round(mk, 4), "cv_rmse_std": round(sk, 4)})
knn_table = pd.DataFrame(rows)
best_k = int(knn_table.loc[knn_table["cv_rmse_mean"].idxmin(), "k"])
print(knn_table.to_string(index=False))
print("best k:", best_k)

p = make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False)
mk, sk = cv_rmse(p)
vk = val_rmse(p)
log_run(f"knn_k{best_k}", "KNeighborsRegressor", {"n_neighbors": best_k}, mk, sk, vk, "k chosen by 5-fold CV")
fragment.append("kNN: mean cross-validated RMSE for each k (odd k from 3 to 31):\n")
fragment.append(md_table(knn_table) + "\n")
fragment.append(f"Chosen k = {best_k} (lowest mean CV RMSE); validation RMSE {vk:.3f}.\n")

# ---------- Ridge, Lasso, ElasticNet ----------
fragment.append("## 3. Regularisation (penalty chosen by 5-fold CV over a logarithmic grid)\n")
alphas = np.logspace(-5, 2, 11)
makers = {
    "Ridge": lambda a: Ridge(alpha=a),
    "Lasso": lambda a: Lasso(alpha=a, max_iter=20000),
    "ElasticNet": lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000),
}
best_alpha = {}
for name, maker in makers.items():
    rows = []
    for a in alphas:
        mm, ss = cv_rmse(make_pipeline(maker(a), freq, linear=True))
        rows.append({"alpha": round(float(a), 5), "cv_rmse_mean": round(mm, 4), "cv_rmse_std": round(ss, 4)})
    table = pd.DataFrame(rows)
    a_best = float(table.loc[table["cv_rmse_mean"].idxmin(), "alpha"])
    best_alpha[name] = a_best
    print(name, "grid:")
    print(table.to_string(index=False))
    print(name, "best alpha:", a_best)

    pbest = make_pipeline(maker(a_best), freq, linear=True)
    mm, ss = cv_rmse(pbest)
    vv = val_rmse(pbest)
    log_run(f"{name.lower()}_best", name, {"alpha": a_best}, mm, ss, vv, "alpha chosen by 5-fold CV")
    fragment.append(f"### {name}\n")
    fragment.append(md_table(table) + "\n")
    fragment.append(f"Chosen alpha = {a_best}; validation RMSE {vv:.3f}.\n")

    if name == "Lasso":
        pbest.fit(X, y)
        c = pd.Series(pbest.named_steps["model"].coef_, index=feature_names(pbest))
        zeros = list(c[c == 0].index)
        print("Lasso zero coefficients:", len(zeros), zeros)
        fragment.append(f"Lasso sets {len(zeros)} coefficients exactly to zero: {zeros}. (A zeroed dummy means 'no different from its baseline category'.)\n")

with open("reports/eta_part_A.md", "w", encoding="utf-8") as f:
    f.write("\n".join(fragment))
print("wrote reports/eta_part_A.md and updated experiments/experiment_log.csv")