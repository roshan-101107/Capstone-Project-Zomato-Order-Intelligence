import glob
import json
import os
import sys

os.environ.setdefault("USE_STUB", "1")      # set USE_STUB=0 in the terminal to try the real language model
sys.path.insert(0, os.getcwd())

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from app.rag import answer
from guardrails.input_guard import BLOCK_MESSAGE, check_input, harmful_check
from guardrails.output_guard import sanitize_output
from src.features import build_features  # noqa: F401  (needed to load the pipelines)
from src.recommender import fit_model, top_n

st.set_page_config(page_title="Zomato Order Intelligence", layout="wide")
st.title("Zomato Order Intelligence: one window for every result")


@st.cache_resource
def load_models():
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    return eta, cancel, thr


@st.cache_data
def scored_test():
    eta, cancel, thr = load_models()
    test = pd.read_csv("data/test.csv")
    test["pred_eta_min"] = eta.predict(test)
    test["cancel_risk"] = cancel.predict_proba(test)[:, 1]
    test["flag"] = (test["cancel_risk"] >= thr).astype(int)
    return test


@st.cache_data
def low_edge():
    sw = pd.read_csv("experiments/cancel_cost_sweep.csv")
    return float(sw.loc[sw["cost_per_1000"] <= 1.10 * sw["cost_per_1000"].min(), "threshold"].min())


@st.cache_resource
def shap_parts():
    _, cancel, _ = load_models()
    names = [n.split("__", 1)[1] for n in cancel.named_steps["prep"].get_feature_names_out()]
    return shap.TreeExplainer(cancel.named_steps["model"]), names


@st.cache_resource
def rec_model():
    return fit_model(pd.read_csv("data/interactions.csv"))


def band(p, thr):
    t_low = low_edge()
    return "high: human support call" if p >= thr else ("medium: confirmation message" if p >= t_low else "low: no action")


eta_pipe, cancel_pipe, thr = load_models()
test = scored_test()
tabs = st.tabs(["Overview", "Orders and risk", "Predict an order", "Customers", "Anomalies",
                "Recommendations", "Support chat", "Reports"])

# ---------------- Overview ----------------
with tabs[0]:
    train = pd.read_csv("data/train.csv")
    base = float(train["delivery_time_min"].mean())
    y = test["delivery_time_min"]
    rmse = float(np.sqrt(((y - test["pred_eta_min"]) ** 2).mean()))
    base_rmse = float(np.sqrt(((y - base) ** 2).mean()))
    c = test["cancelled"]
    fn = int(((test["flag"] == 0) & (c == 1)).sum())
    fp = int(((test["flag"] == 1) & (c == 0)).sum())
    tp = int(((test["flag"] == 1) & (c == 1)).sum())
    cost = (120 * fn + 15 * fp) / len(test) * 1000
    flag_none = 120 * int(c.sum()) / len(test) * 1000
    st.subheader("Delivery-time model (test set)")
    a, b, d = st.columns(3)
    a.metric("Test RMSE (minutes)", f"{rmse:.3f}", f"{100 * (1 - rmse / base_rmse):.1f}% better than baseline")
    b.metric("Baseline RMSE", f"{base_rmse:.3f}")
    d.metric("Target (30% better)", f"{0.7 * base_rmse:.3f}")
    st.subheader("Cancellation-risk model (test set, cost-chosen threshold)")
    a, b, d, e = st.columns(4)
    a.metric("Threshold", f"{thr:.2f}")
    b.metric("PR-AUC", f"{average_precision_score(c, test['cancel_risk']):.3f}", f"no-skill {c.mean():.3f}")
    d.metric("Recall / precision", f"{tp / (tp + fn):.2f} / {tp / (tp + fp):.2f}")
    e.metric("Cost per 1,000 orders", f"INR {cost:,.0f}", f"flag nothing: INR {flag_none:,.0f}", delta_color="off")
    st.caption("Everything above is computed live from the saved pipelines and data/test.csv.")

# ---------------- Orders and risk ----------------
with tabs[1]:
    c1, c2, c3 = st.columns(3)
    cities = c1.multiselect("City", sorted(test["city"].unique()), default=[])
    weathers = c2.multiselect("Weather", ["clear", "rain", "heavy_rain"], default=[])
    only_flagged = c3.checkbox("Only flagged orders (high risk)")
    view = test.copy()
    if cities:
        view = view[view["city"].isin(cities)]
    if weathers:
        view = view[view["weather"].isin(weathers)]
    if only_flagged:
        view = view[view["flag"] == 1]
    view = view.sort_values("cancel_risk", ascending=False)
    view["risk band"] = [band(p, thr) for p in view["cancel_risk"]]
    show = ["order_id", "city", "weather", "payment_mode", "distance_km", "order_value_inr",
            "pred_eta_min", "delivery_time_min", "cancel_risk", "risk band", "cancelled"]
    st.write(f"{len(view)} orders")
    st.dataframe(view[show].round(3), height=330, use_container_width=True)
    if len(view):
        oid = st.selectbox("Explain one order (top 300 by risk)", view["order_id"].head(300).tolist())
        row = test[test["order_id"] == oid]
        explainer, names = shap_parts()
        Xt = np.asarray(cancel_pipe[:-1].transform(row), dtype=float)
        sv = explainer.shap_values(Xt)[0]
        top = pd.Series(sv, index=names).reindex(pd.Series(sv, index=names).abs().sort_values(ascending=False).index)[:8]
        st.write(f"Order {oid}: predicted risk {float(row['cancel_risk'].iloc[0]):.3f}. "
                 "Bars show what pushes the risk up (positive) or down (negative).")
        st.bar_chart(top)

# ---------------- Predict an order ----------------
with tabs[2]:
    with st.form("order"):
        a, b, c3 = st.columns(3)
        restaurant_id = a.number_input("Restaurant id", 1, 240, 12)
        city = b.selectbox("City", ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"], index=4)
        order_ts = c3.text_input("Order time", "2026-03-14 20:15")
        a, b, c3 = st.columns(3)
        items = a.number_input("Items", 1, 40, 3)
        value = b.number_input("Order value (INR)", 50.0, 40000.0, 640.0)
        dist = c3.number_input("Distance (km)", 0.1, 30.0, 4.2)
        a, b, c3, d = st.columns(4)
        load = a.number_input("Rider load", 0.0, 10.0, 2.0, step=1.0)
        weather = b.selectbox("Weather", ["clear", "rain", "heavy_rain"], index=1)
        pay = c3.selectbox("Payment", ["upi", "card", "cod", "wallet"], index=2)
        promo = d.selectbox("Promo used", [0, 1])
        go = st.form_submit_button("Predict")
    if go:
        row = pd.DataFrame([{"restaurant_id": int(restaurant_id), "order_ts": order_ts, "city": city,
                             "items": int(items), "order_value_inr": float(value), "distance_km": float(dist),
                             "rider_load": float(load), "weather": weather, "payment_mode": pay, "promo_used": int(promo)}])
        eta = float(eta_pipe.predict(row)[0])
        p = float(cancel_pipe.predict_proba(row)[0, 1])
        a, b, c3 = st.columns(3)
        a.metric("Estimated delivery time", f"{eta:.0f} min", f"range about {eta - 6.9:.0f} to {eta + 6.9:.0f} min", delta_color="off")
        b.metric("Cancellation risk", f"{p:.1%}", "flagged" if p >= thr else "not flagged", delta_color="off")
        c3.metric("Oversight band", band(p, thr))

# ---------------- Customers ----------------
with tabs[3]:
    cust = pd.read_csv("data/customers.csv")
    feats = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X = StandardScaler().fit_transform(cust[feats])
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    cust["segment"] = km.labels_.astype(str)
    pcs = PCA(n_components=2, random_state=42).fit_transform(X)
    cust["PC1"], cust["PC2"] = pcs[:, 0], pcs[:, 1]
    prof = cust.groupby("segment").agg(customers=("customer_id", "count"), **{f: (f, "mean") for f in feats}).round(2)
    st.subheader("Three customer segments (K-Means, K = 3)")
    st.dataframe(prof, use_container_width=True)
    st.scatter_chart(cust, x="PC1", y="PC2", color="segment")

# ---------------- Anomalies ----------------
with tabs[4]:
    orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
    v = orders["order_value_inr"]
    z = (v - v.mean()) / v.std()
    flagged = orders[z.abs() > 3].sort_values("order_value_inr", ascending=False)
    truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
    hit = len(set(flagged["order_id"]) & truth)
    a, b, c3 = st.columns(3)
    a.metric("Flagged by z-score rule", len(flagged))
    b.metric("Precision", f"{hit / len(flagged):.2f}")
    c3.metric("Recall", f"{hit / len(truth):.2f}")
    st.dataframe(flagged[["order_id", "city", "items", "order_value_inr", "distance_km"]], height=330, use_container_width=True)

# ---------------- Recommendations ----------------
with tabs[5]:
    user = st.number_input("User id (1 to 3000)", 1, 3000, 1)
    m = rec_model()
    rest = pd.read_csv("data/restaurants.csv")
    st.write(f"This user has rated {int(m['M'][user - 1].sum())} restaurants.")
    top = pd.DataFrame(top_n(m, user - 1), columns=["restaurant_id", "predicted_rating"])
    st.dataframe(top.merge(rest, on="restaurant_id", how="left"), use_container_width=True)

# ---------------- Support chat ----------------
with tabs[6]:
    st.caption("Runs the input guard, the harmful-content policy, retrieval with both guardrails and the output guard.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for who, text in st.session_state.chat:
        st.chat_message(who).write(text)
    q = st.chat_input("Ask a policy question")
    if q:
        st.chat_message("user").write(q)
        gi, hc = check_input(q), harmful_check(q)
        if gi["blocked"]:
            reply, note = BLOCK_MESSAGE, "input guard blocked"
        elif hc["category"] != "none":
            reply, note = hc["message"], f"harmful-content policy: {hc['category']}"
        else:
            r = answer(q)
            reply = sanitize_output(r["answer"])
            note = f"refused: {r['refused']} | sources: {r['sources']} | top similarity: {r['top_similarity']}"
        st.chat_message("assistant").write(reply + f"\n\n*{note}*")
        st.session_state.chat += [("user", q), ("assistant", reply + f"\n\n*{note}*")]

# ---------------- Reports ----------------
with tabs[7]:
    files = sorted(glob.glob("reports/part*.md")) + [f for f in ["docs/verification_log.md"] if os.path.exists(f)]
    pick = st.selectbox("Report", files)
    st.markdown(open(pick, encoding="utf-8").read())