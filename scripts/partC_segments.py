import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.report import md_table

FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
CHOSEN_K = 3

cust = pd.read_csv("data/customers.csv")
X = StandardScaler().fit_transform(cust[FEATURES])
D = cdist(X, X)


def dunn_index(labels):
    different = labels[:, None] != labels[None, :]
    smallest_gap_between = D[different].min()
    largest_spread_inside = max(
        D[np.ix_(labels == c, labels == c)].max() for c in np.unique(labels)
    )
    return float(smallest_gap_between / largest_spread_inside)


# ---------- task 1: K-Means for K = 2 to 7 ----------
rows, prev = [], None
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    wcss = float(km.inertia_)
    rows.append({
        "K": k,
        "within_cluster_SS": round(wcss, 2),
        "drop_from_previous_K_pct": round(100 * (prev - wcss) / prev, 1) if prev else "",
        "dunn_index": round(dunn_index(km.labels_), 4),
    })
    prev = wcss
k_table = pd.DataFrame(rows)
print(k_table.to_string(index=False))
best_dunn_k = int(k_table.loc[k_table["dunn_index"].idxmax(), "K"])
print("K with the highest Dunn index:", best_dunn_k, "| chosen K in this script:", CHOSEN_K)

# ---------- task 2: profiles of the chosen K ----------
km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42).fit(X)
cust["segment"] = km.labels_
profile = cust.groupby("segment").agg(
    customers=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean"),
).round(2).reset_index()
print(profile.to_string(index=False))

# ---------- PCA on the four standardised features ----------
pca = PCA(random_state=42).fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6, "explained variance ratios do not sum to 1"
cum = np.cumsum(evr)
n95 = int(np.argmax(cum >= 0.95) + 1)
pca_table = pd.DataFrame({
    "component": [f"PC{i + 1}" for i in range(len(evr))],
    "explained_variance_ratio": evr.round(4),
    "cumulative": cum.round(4),
})
coords = pca.transform(km.cluster_centers_)[:, :2]
centroid_table = pd.DataFrame({
    "segment": range(CHOSEN_K),
    "PC1": coords[:, 0].round(3),
    "PC2": coords[:, 1].round(3),
})
print(pca_table.to_string(index=False))
print("components needed for 95 percent of the variance:", n95, "| ratios sum to", round(float(evr.sum()), 6))
print(centroid_table.to_string(index=False))

frag = ["## 1. Segmentation (K-Means on the four standardised behaviour columns, 10 initialisations, seed 42)\n"]
frag.append(md_table(k_table) + "\n")
frag.append(f"Highest Dunn index at K = {best_dunn_k}. Chosen K = {CHOSEN_K}.\n")
frag.append("## 2. Segment profiles (unscaled means)\n")
frag.append(md_table(profile) + "\n")
frag.append("## 3. PCA on the four standardised features\n")
frag.append(md_table(pca_table) + "\n")
frag.append(f"Components needed to keep 95 percent of the variance: {n95}. The ratios sum to {float(evr.sum()):.6f}.\n")
frag.append("PCA coordinates of each cluster centroid:\n")
frag.append(md_table(centroid_table) + "\n")
with open("reports/partC_seg.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partC_seg.md")