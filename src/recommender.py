import numpy as np

N_USERS, N_ITEMS = 3000, 80


def fit_model(df):
    R = np.zeros((N_USERS, N_ITEMS))
    M = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    R[df["user_id"].to_numpy() - 1, df["restaurant_id"].to_numpy() - 1] = df["rating"].to_numpy()
    M[df["user_id"].to_numpy() - 1, df["restaurant_id"].to_numpy() - 1] = True
    counts = M.sum(axis=1)
    means = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(means)[:, None], 0.0)
    norms = np.sqrt((C ** 2).sum(axis=0))
    denom = np.outer(norms, norms)
    S = np.divide(C.T @ C, denom, out=np.zeros((N_ITEMS, N_ITEMS)), where=denom > 0)
    np.fill_diagonal(S, 0.0)
    return {"M": M, "C": C, "S": S, "means": means, "global": float(df["rating"].mean())}


def predict_rating(model, u, i):
    mean = model["means"][u]
    if np.isnan(mean):
        return model["global"]
    rated = np.where(model["M"][u])[0]
    sims = model["S"][i, rated]
    keep = sims > 0
    rated, sims = rated[keep], sims[keep]
    if len(sims) == 0:
        return float(mean)
    order = np.lexsort((rated, -sims))[:10]
    rated, sims = rated[order], sims[order]
    return float(mean + (sims * model["C"][u, rated]).sum() / np.abs(sims).sum())


def top_n(model, u, n=5):
    cands = [(i + 1, round(predict_rating(model, u, i), 6)) for i in range(N_ITEMS) if not model["M"][u, i]]
    cands.sort(key=lambda t: (-t[1], t[0]))
    return cands[:n]