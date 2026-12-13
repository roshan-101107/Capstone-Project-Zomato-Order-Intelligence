import os

import numpy as np
import pandas as pd

from src.report import md_table

ratings = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
n_ratings = len(ratings)
sparsity = 1 - n_ratings / (N_USERS * N_ITEMS)
print("ratings:", n_ratings, "| users x restaurants:", N_USERS, "x", N_ITEMS, "| sparsity:", round(sparsity, 4))


def fit(df):
    R = np.zeros((N_USERS, N_ITEMS))
    M = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    R[df["user_id"].to_numpy() - 1, df["restaurant_id"].to_numpy() - 1] = df["rating"].to_numpy()
    M[df["user_id"].to_numpy() - 1, df["restaurant_id"].to_numpy() - 1] = True
    counts = M.sum(axis=1)
    means = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(means)[:, None], 0.0)          # mean-centred, unrated = 0
    norms = np.sqrt((C ** 2).sum(axis=0))
    denom = np.outer(norms, norms)
    S = np.divide(C.T @ C, denom, out=np.zeros((N_ITEMS, N_ITEMS)), where=denom > 0)
    np.fill_diagonal(S, 0.0)
    return {"M": M, "C": C, "S": S, "means": means, "global": float(df["rating"].mean())}


def predict(model, u, i):
    mean = model["means"][u]
    if np.isnan(mean):
        return model["global"]                                       # user has no training rating
    rated = np.where(model["M"][u])[0]
    sims = model["S"][i, rated]
    keep = sims > 0
    rated, sims = rated[keep], sims[keep]
    if len(sims) == 0:
        return float(mean)                                           # no positive-similarity neighbour
    order = np.lexsort((rated, -sims))[:10]                          # highest similarity, ties by smaller id
    rated, sims = rated[order], sims[order]
    return float(mean + (sims * model["C"][u, rated]).sum() / np.abs(sims).sum())


# ---------- 20 percent hold-out, fit on the 80 percent ----------
rng = np.random.default_rng(42)
test_idx = rng.choice(n_ratings, size=int(0.2 * n_ratings), replace=False)
is_test = np.zeros(n_ratings, dtype=bool)
is_test[test_idx] = True
train_r, test_r = ratings[~is_test], ratings[is_test]
model = fit(train_r)

y = test_r["rating"].to_numpy()
global_pred = np.full(len(y), model["global"])
item_pred = np.array([predict(model, u - 1, i - 1)
                      for u, i in zip(test_r["user_id"], test_r["restaurant_id"])])
rmse_global = float(np.sqrt(np.mean((y - global_pred) ** 2)))
rmse_item = float(np.sqrt(np.mean((y - item_pred) ** 2)))
print("train ratings:", len(train_r), "| test ratings:", len(test_r))
print("test RMSE, global-mean predictor:", round(rmse_global, 4))
print("test RMSE, item-based predictor:", round(rmse_item, 4))

# ---------- top-5 lists after refitting on all ratings ----------
full = fit(ratings)
lists = []
for user in (1, 2, 3):
    u = user - 1
    candidates = [(i + 1, round(predict(full, u, i), 6)) for i in range(N_ITEMS) if not full["M"][u, i]]
    candidates.sort(key=lambda t: (-t[1], t[0]))
    top5 = candidates[:5]
    print(f"user {user}: {len(full['M'][u].nonzero()[0])} ratings, mean {full['means'][u]:.2f} -> {[(r, p) for r, p in top5]}")
    for rank, (rest, pred) in enumerate(top5, start=1):
        lists.append({"user_id": user, "rank": rank, "restaurant_id": rest, "predicted_rating": pred})
top_table = pd.DataFrame(lists)

frag = ["## 6. Item-based collaborative filtering\n"]
frag.append(f"Matrix: {N_USERS} users x {N_ITEMS} restaurants, {n_ratings} ratings, sparsity {sparsity:.4f}. "
            "20 percent of the ratings (seed 42) were held out; similarities and user means were fitted on the other 80 percent.\n")
frag.append("Neighbour rule: the restaurants the user rated in training that have positive similarity to the target restaurant; the (at most) 10 with the highest similarity are kept (ties broken by smaller restaurant_id); "
            "prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). With no positive neighbour the user's mean is used; with no training rating at all, the global training mean.\n")
frag.append(md_table(pd.DataFrame([
    {"predictor": "global mean", "test_rmse": round(rmse_global, 4)},
    {"predictor": "item-based", "test_rmse": round(rmse_item, 4)},
])) + "\n")
frag.append("Top-5 restaurants not already rated by the user, after refitting on all ratings:\n")
frag.append(md_table(top_table) + "\n")
with open("reports/partC_rec.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))

# ---------- assemble the full Part C report ----------
parts = ["# Part C: customer segmentation, anomaly detection and recommendation\n"]
for name in ["reports/partC_seg.md", "reports/partC_anom.md", "reports/partC_rec.md"]:
    with open(name, "r", encoding="utf-8") as f:
        parts.append(f.read() + "\n")
if os.path.exists("docs/partC_notes.md"):
    with open("docs/partC_notes.md", "r", encoding="utf-8") as f:
        parts.append("## 7. My interpretation\n\n" + f.read() + "\n")
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("wrote reports/partC_customer_intelligence.md")
