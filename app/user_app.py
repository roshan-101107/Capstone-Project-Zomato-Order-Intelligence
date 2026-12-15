import datetime as dt
import json
import os
import sys

os.environ.setdefault("USE_STUB", "1")          # set USE_STUB=0 in the terminal to try the real language model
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
from app.replies import FAQ, FRIENDLY_REFUSAL, SCOPE_NOTE, compose_reply
from guardrails.input_guard import BLOCK_MESSAGE, check_input, harmful_check
from guardrails.output_guard import sanitize_output
from src.features import build_features  # noqa: F401  (needed to load the pipelines)
from src.recommender import fit_model, top_n

st.set_page_config(page_title="Zomato Order Intelligence", page_icon="🍽️", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] {background:#18181b;}
[data-testid="stSidebar"] * {color:#f4f4f5;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 12px;border-radius:12px;width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#2b2b30;}
.brand .logo {font-weight:800;font-style:italic;font-size:30px;color:#E23744;letter-spacing:-1px;}
.brand .sub {font-size:11px;letter-spacing:2px;color:#a1a1aa;}
.eyebrow {color:#E23744;font-size:12px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;}
.hero {background:linear-gradient(135deg,#ffffff,#fff3f3);border:1px solid #f3d6d9;border-radius:24px;padding:36px 40px;}
.hero h1 {font-size:48px;line-height:1.05;margin:6px 0 10px 0;font-weight:800;}
.hero .red {color:#E23744;}
.banner {background:linear-gradient(135deg,#e8404d,#a80f1c);border-radius:22px;padding:42px 28px;color:#fff;text-align:center;}
.banner .logo {font-weight:800;font-style:italic;font-size:44px;}
.banner .tag {font-size:20px;color:#ffd35c;font-weight:700;}
.result {border:1px solid #f1d4d6;border-radius:20px;padding:24px;background:#fff9f9;}
.result .big {font-size:58px;font-weight:800;color:#E23744;line-height:1;}
.pill {display:inline-block;padding:4px 12px;border-radius:99px;font-size:12px;font-weight:700;}
.pill.low {background:#e7f6ec;color:#17803d;} .pill.medium {background:#fff4d6;color:#a16207;} .pill.high {background:#fde4e6;color:#b3121f;}
.stButton > button[kind="primary"], [data-testid="baseButton-primary"] {background:linear-gradient(180deg,#e8404d,#c21f2e);border:0;color:#fff;border-radius:12px;font-weight:700;}
.foot {color:#a1a1aa;font-size:12px;text-align:center;margin-top:30px;} [data-testid="stStatusWidget"] {display:none !important;}
[data-testid="stSpinner"] {display:none !important;}
* {animation:none !important; transition:none !important;}
</style>
""", unsafe_allow_html=True)

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = {"Clear": "clear", "Rain": "rain", "Heavy rain": "heavy_rain"}
PAY = {"UPI": "upi", "Card": "card", "Cash": "cod", "Wallet": "wallet"}
PRESETS = {
    "Heavy rain": ("Weather set to heavy rain", {"weather": "heavy_rain"}),
    "Dinner rush": ("Order time set to 8:00 pm", {"hour": "20:00"}),
    "Late night": ("Order time set to 11:30 pm", {"hour": "23:30"}),
    "Promotion applied": ("Promotion used set to yes", {"promo_used": 1}),
    "Long distance": ("Distance set to 9 km", {"distance_km": 9.0}),
    "Large order": ("12 items, INR 2,400", {"items": 12, "order_value_inr": 2400.0}),
}
LABELS = {"rider_load": "the rider's workload", "distance_km": "the distance", "order_value_inr": "the order value",
          "payment_mode_cod": "cash on delivery", "promo_used": "the promotion", "weather_heavy_rain": "heavy rain",
          "weather_rain": "rain", "items": "the number of items", "is_peak": "the peak hour",
          "dist_x_rain": "distance in rain", "restaurant_freq": "the restaurant's order volume",
          "hour_sin": "the time of day", "hour_cos": "the time of day"}


# ---------------- cached resources ----------------
@st.cache_resource(show_spinner=False)
def load_models():
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    return eta, cancel, thr


@st.cache_data(show_spinner=False)
def restaurants():
    return pd.read_csv("data/restaurants.csv")


@st.cache_data(show_spinner=False)
def scored_test():
    eta, cancel, thr = load_models()
    t = pd.read_csv("data/test.csv")
    t["pred_eta_min"] = eta.predict(t)
    t["cancel_risk"] = cancel.predict_proba(t)[:, 1]
    t["flag"] = (t["cancel_risk"] >= thr).astype(int)
    return t


@st.cache_data(show_spinner=False)
def low_edge():
    sw = pd.read_csv("experiments/cancel_cost_sweep.csv")
    return float(sw.loc[sw["cost_per_1000"] <= 1.10 * sw["cost_per_1000"].min(), "threshold"].min())


@st.cache_resource(show_spinner=False)
def shap_parts():
    _, cancel, _ = load_models()
    names = [n.split("__", 1)[1] for n in cancel.named_steps["prep"].get_feature_names_out()]
    return shap.TreeExplainer(cancel.named_steps["model"]), names


@st.cache_resource(show_spinner=False)
def rec_model():
    return fit_model(pd.read_csv("data/interactions.csv"))


eta_pipe, cancel_pipe, THR = load_models()

for key, default in [("page", "Overview"), ("chat", []), ("history", []), ("pending", None)]:
    st.session_state.setdefault(key, default)
PAGES = ["Overview", "Delivery time", "Cancellation risk", "AI Support", "Customer intelligence",
         "System & settings", "Help & tutorial"]


def go(page):
    st.session_state.page = page


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<div class="brand"><span class="logo">zomato</span><br><span class="sub">ORDER INTELLIGENCE</span></div>',
                unsafe_allow_html=True)
    st.markdown("&nbsp;")
    st.radio("Workspace", PAGES, key="page", label_visibility="collapsed")
    st.markdown("&nbsp;")
    st.success("Connected: models loaded")
    st.caption("Model signals, with people in the loop.")
page = st.session_state.page


# ---------------- prediction helpers ----------------
def eta_of(order):
    return float(eta_pipe.predict(pd.DataFrame([order]))[0])


def risk_of(order):
    return float(cancel_pipe.predict_proba(pd.DataFrame([order]))[0, 1])


def apply_preset(order, change):
    o = dict(order)
    for k, v in change.items():
        if k == "hour":
            o["order_ts"] = o["order_ts"].split(" ")[0] + " " + v
        else:
            o[k] = v
    return o


def band_of(p):
    return "High" if p >= THR else ("Medium" if p >= low_edge() else "Low")


ACTIONS = {"High": "Ask a human agent to call the customer and confirm the order.",
           "Medium": "Send an automated confirmation message.", "Low": "No action needed."}


def run_eta(order):
    eta, d = eta_of(order), order["distance_km"]
    kind = "short" if d <= 2 else ("medium" if d <= 5 else "long")
    notes = [f"A distance of {d:g} km is a {kind} trip; each extra kilometre adds about "
             f"{eta_of({**order, 'distance_km': d + 1}) - eta:.1f} min."]
    if order["weather"] != "clear":
        diff = eta - eta_of({**order, "weather": "clear"})
        notes.append(f"{'Heavy rain' if order['weather'] == 'heavy_rain' else 'Rain'} adds about {diff:.0f} min compared with clear weather.")
    if 19 <= int(order["order_ts"][11:13]) <= 21:
        notes.append(f"The dinner rush (7 to 9 pm) adds about {eta - eta_of(apply_preset(order, {'hour': '15:00'})):.0f} min compared with mid-afternoon.")
    if d > 18:
        notes.append("This distance is beyond what the model saw in training (about 18 km), so treat it as a rough guess.")
    return {"eta": eta, "lo": eta - 6.9, "hi": eta + 6.9, "notes": notes}


def run_risk(order):
    p = risk_of(order)
    explainer, names = shap_parts()
    x = np.asarray(cancel_pipe[:-1].transform(pd.DataFrame([order])), dtype=float)
    sv = explainer.shap_values(x)[0]
    reasons = {}
    for i in np.argsort(-np.abs(sv))[:5]:
        label = LABELS.get(names[i], names[i].replace("_", " "))
        reasons.setdefault(label, f"{label} {'raises' if sv[i] > 0 else 'lowers'} the risk")
    return {"p": p, "band": band_of(p), "reasons": list(reasons.values())[:4]}


def save_history(kind, order, summary):
    st.session_state.history.insert(0, {"time": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "model": kind,
                                        "inputs": order, "result": summary})
    del st.session_state.history[50:]


def order_form(prefix):
    rest = restaurants()
    labels = {int(r.restaurant_id): f"#{int(r.restaurant_id)} · {r.cuisine} · rated {r.rating} · {r.avg_prep_min} min prep · price tier {int(r.price_tier)}"
              for r in rest.itertuples()}
    rid = st.selectbox("Restaurant", list(labels), index=5, format_func=labels.get, key=f"{prefix}_rest")
    a, b = st.columns(2)
    day = a.date_input("Order date", dt.date(2026, 12, 12), key=f"{prefix}_date")
    tm = b.time_input("Order time", dt.time(20, 48), key=f"{prefix}_time")
    a, b = st.columns(2)
    city = a.selectbox("City", CITIES, index=1, key=f"{prefix}_city")
    items = b.number_input("Items", 1, 100, 4, key=f"{prefix}_items")
    tier = int(rest.loc[rest["restaurant_id"] == rid, "price_tier"].iloc[0])
    value = float(round(items * 190 * (1 + 0.15 * (tier - 1))))
    a, b = st.columns(2)
    a.metric("Estimated order value", f"INR {value:,.0f}")
    a.caption(f"Worked out from {items} items and price tier {tier} (about INR 190 per item at tier 1). Not editable.")
    dist = b.number_input("Restaurant distance (km)", 0.1, 200.0, 2.7, key=f"{prefix}_dist")
    a, b = st.columns(2)
    load = a.number_input("Rider load (orders already assigned)", 0.0, 10.0, 2.0, step=1.0, key=f"{prefix}_load")
    promo = b.radio("Promotion used", ["No", "Yes"], horizontal=True, key=f"{prefix}_promo")
    weather = st.radio("Weather", list(WEATHER), horizontal=True, key=f"{prefix}_weather")
    pay = st.radio("Payment mode", list(PAY), horizontal=True, key=f"{prefix}_pay")
    return {"restaurant_id": int(rid), "order_ts": f"{day:%Y-%m-%d} {tm:%H:%M}", "city": city, "items": int(items),
            "order_value_inr": value, "distance_km": float(dist), "rider_load": float(load),
            "weather": WEATHER[weather], "payment_mode": PAY[pay], "promo_used": 1 if promo == "Yes" else 0}


def scenarios(order, kind, fn, fmt):
    st.markdown('<div class="eyebrow">Compare scenarios</div>', unsafe_allow_html=True)
    st.write("What changes if... Each scenario changes one thing and sends a separate prediction through the same model.")
    chosen = st.multiselect("Scenarios", list(PRESETS), key=f"{kind}_presets",
                            format_func=lambda k: f"{k}: {PRESETS[k][0]}")
    if st.button("Compare scenarios", key=f"{kind}_compare") and chosen:
        base = fn(order)
        rows = [{"scenario": "Current order", "result": fmt(base), "change": "-"}]
        for k in chosen:
            v = fn(apply_preset(order, PRESETS[k][1]))
            rows.append({"scenario": k, "result": fmt(v), "change": f"{v - base:+.1f}" if kind == "eta" else f"{100 * (v - base):+.1f} points"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------- pages ----------------
if page == "Overview":
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="hero"><div class="eyebrow">Zomato order intelligence</div>'
                    '<h1>Every order.<br><span class="red">Smarter decisions.</span></h1>'
                    '<p>Predict delivery times, assess cancellation risk and resolve customer questions with machine-learning systems built around the project data.</p></div>',
                    unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.button("Predict delivery time", type="primary", on_click=go, args=("Delivery time",), use_container_width=True)
        b.button("Check cancellation risk", on_click=go, args=("Cancellation risk",), use_container_width=True)
        c.button("Ask AI Support", on_click=go, args=("AI Support",), use_container_width=True)
    with right:
        st.markdown('<div class="banner"><span class="logo">zomato</span><br><span class="tag">Order Intelligence</span>'
                    '<br><small>ETA · Risk · Support · People stay in control</small></div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.success("ETA model: ready")
    b.success("Cancellation model: ready")
    c.success("Support retrieval: available")
    d.success("Backend: connected")
    test = scored_test()
    base = float(pd.read_csv("data/train.csv")["delivery_time_min"].mean())
    y = test["delivery_time_min"]
    rmse = float(np.sqrt(((y - test["pred_eta_min"]) ** 2).mean()))
    base_rmse = float(np.sqrt(((y - base) ** 2).mean()))
    c1 = test["cancelled"]
    fn_ = int(((test["flag"] == 0) & (c1 == 1)).sum())
    fp_ = int(((test["flag"] == 1) & (c1 == 0)).sum())
    tp_ = int(((test["flag"] == 1) & (c1 == 1)).sum())
    st.markdown('<div class="eyebrow">Executive snapshot</div>', unsafe_allow_html=True)
    st.subheader("Project signals at a glance")
    a, b, c, d = st.columns(4)
    a.metric("Typical ETA error", f"{rmse:.1f} min", f"{100 * (1 - rmse / base_rmse):.0f}% better than the baseline", delta_color="off")
    b.metric("Cancellations caught", f"{tp_ / (tp_ + fn_):.0%}", f"{tp_ / (tp_ + fp_):.0%} of flags are real", delta_color="off")
    c.metric("Cancellation PR-AUC", f"{average_precision_score(c1, test['cancel_risk']):.2f}", f"guessing: {c1.mean():.2f}", delta_color="off")
    d.metric("Cost per 1,000 orders", f"INR {(120 * fn_ + 15 * fp_) / len(test) * 1000:,.0f}",
             f"flag nothing: INR {120 * int(c1.sum()) / len(test) * 1000:,.0f}", delta_color="off")

elif page == "Delivery time":
    st.markdown('<div class="eyebrow">Delivery time</div>', unsafe_allow_html=True)
    st.title("How long will this order take?")
    left, right = st.columns([1.3, 1])
    with left, st.container(border=True):
        st.subheader("What are we looking at?")
        order = order_form("eta")
        if st.button("Predict delivery time", type="primary", key="eta_go"):
            res = run_eta(order)
            st.session_state.eta_res = res
            save_history("ETA", order, f"{res['eta']:.0f} min")
    with right:
        res = st.session_state.get("eta_res")
        if res:
            st.markdown(f'<div class="result"><div class="eyebrow">Your estimate</div><div class="big">{res["eta"]:.0f} min</div>'
                        f'<p>Most likely between {res["lo"]:.0f} and {res["hi"]:.0f} min (80% range).</p></div>', unsafe_allow_html=True)
            st.markdown("**How to read this result**")
            for n in res["notes"]:
                st.write("• " + n)
            st.caption("Actual model output only. Typical error is about 5 minutes, larger for long distances.")
        else:
            st.info("Your estimate will appear here. Nothing is predicted until you send a request.")
    scenarios(order, "eta", eta_of, lambda v: f"{v:.0f} min")

elif page == "Cancellation risk":
    st.markdown('<div class="eyebrow">Cancellation risk</div>', unsafe_allow_html=True)
    st.title("Spot the risk before it happens.")
    st.write("Evaluate the saved model's probability and decision threshold to support proactive, human-reviewed decisions.")
    left, right = st.columns([1.3, 1])
    with left, st.container(border=True):
        st.subheader("What are we looking at?")
        order = order_form("risk")
        if st.button("Check cancellation risk", type="primary", key="risk_go"):
            res = run_risk(order)
            st.session_state.risk_res = res
            save_history("Cancellation risk", order, f"{res['p']:.1%} ({res['band']})")
    with right:
        res = st.session_state.get("risk_res")
        if res:
            st.markdown(f'<div class="result"><div class="eyebrow">Cancellation risk</div><div class="big">{res["p"]:.0%}</div>'
                        f'<p><span class="pill {res["band"].lower()}">{res["band"]} risk</span></p><p>{ACTIONS[res["band"]]}</p></div>',
                        unsafe_allow_html=True)
            st.markdown("**Why the model says this**")
            for r in res["reasons"]:
                st.write("• " + r)
            st.caption(f"Flag threshold {THR:.2f}, chosen by business cost. A person makes the final call.")
        else:
            st.info("Your risk result will appear here. Nothing is predicted until you send a request.")
    scenarios(order, "risk", risk_of, lambda v: f"{v:.0%}")

elif page == "AI Support":
    st.markdown('<div class="eyebrow">AI Support</div>', unsafe_allow_html=True)
    st.title("What can we help with?")

    def ask_this(question):
        st.session_state.pending = question

    def support_reply(q):
        gi, hc = check_input(q), harmful_check(q)
        if gi["blocked"]:
            return BLOCK_MESSAGE, "Blocked by the input guard"
        if hc["category"] != "none":
            return hc["message"], f"Content policy: {hc['category']}"
        r = answer(q)
        if r["refused"]:
            return f"{FRIENDLY_REFUSAL} {SCOPE_NOTE}", "No matching policy"
        weak = (r["top_similarity"] or 0) < 0.5
        return sanitize_output(compose_reply(r["sources"][0], weak)), f"Policy {r['sources'][0]}"

    q = st.chat_input("Ask a delivery, refund, payment or account question")
    if st.session_state.pending:
        q, st.session_state.pending = st.session_state.pending, None
    if q:
        reply, note = support_reply(q)
        st.session_state.chat += [("user", q, ""), ("assistant", reply, note)]
    if not st.session_state.chat:
        st.write("Ask a general question or get help with delivery, refunds, payments and saved support policies. Try one of these:")
        picks = ["ZPOL-RF-01", "ZPOL-RF-02", "ZPOL-RF-03", "ZPOL-DL-01", "ZPOL-DL-02", "ZPOL-PY-01"]
        cols = st.columns(2)
        for i, d in enumerate(picks):
            cols[i % 2].button(FAQ[d][0], key=f"faq_{d}", on_click=ask_this, args=(FAQ[d][0],), use_container_width=True)
    for who, text, note in st.session_state.chat:
        with st.chat_message(who):
            st.write(text)
            if note:
                st.caption(note)
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()

elif page == "Customer intelligence":
    st.markdown('<div class="eyebrow">Customer intelligence</div>', unsafe_allow_html=True)
    st.title("Who are our customers, and what should they see?")
    cust = pd.read_csv("data/customers.csv")
    feats = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X = StandardScaler().fit_transform(cust[feats])
    cust["segment"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X).labels_.astype(str)
    pcs = PCA(n_components=2, random_state=42).fit_transform(X)
    cust["PC1"], cust["PC2"] = pcs[:, 0], pcs[:, 1]
    a, b = st.columns([1, 1.2])
    a.subheader("Customer segments")
    a.dataframe(cust.groupby("segment").agg(customers=("customer_id", "count"), **{f: (f, "mean") for f in feats}).round(2),
                use_container_width=True)
    b.scatter_chart(cust, x="PC1", y="PC2", color="segment")
    st.subheader("Restaurant recommendations")
    user = st.number_input("User id (1 to 3000)", 1, 3000, 1)
    m = rec_model()
    st.write(f"This user has rated {int(m['M'][user - 1].sum())} restaurants.")
    top = pd.DataFrame(top_n(m, user - 1), columns=["restaurant_id", "predicted_rating"])
    st.dataframe(top.merge(restaurants(), on="restaurant_id", how="left"), use_container_width=True, hide_index=True)

elif page == "System & settings":
    st.markdown('<div class="eyebrow">System & settings</div>', unsafe_allow_html=True)
    st.title("System status")
    st.dataframe(pd.DataFrame([
        {"item": "ETA model", "value": "Lasso regression pipeline"},
        {"item": "Cancellation model", "value": f"XGBoost pipeline, flag threshold {THR:.2f}"},
        {"item": "Medium-risk lower edge", "value": f"{low_edge():.2f}"},
        {"item": "Language model", "value": "deterministic stub" if os.environ.get("USE_STUB") == "1" else "local model (Qwen)"},
        {"item": "Saved predictions in this session", "value": len(st.session_state.history)},
    ]), use_container_width=True, hide_index=True)
    st.subheader("Recent predictions")
    st.caption("Up to 50 predictions from this session. Nothing is uploaded.")
    if st.session_state.history:
        st.dataframe(pd.DataFrame([{"time": h["time"], "model": h["model"], "result": h["result"],
                                    "city": h["inputs"]["city"], "distance_km": h["inputs"]["distance_km"],
                                    "weather": h["inputs"]["weather"]} for h in st.session_state.history]),
                     use_container_width=True, hide_index=True)
        a, b = st.columns(2)
        a.download_button("Export JSON", json.dumps(st.session_state.history, indent=1), "predictions.json", "application/json")
        if b.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No saved predictions yet.")

else:
    st.markdown('<div class="eyebrow">Help & tutorial</div>', unsafe_allow_html=True)
    st.title("How to use this workspace")
    st.markdown("1. **Delivery time:** fill in the order and press Predict. The estimate comes with an 80% range and the reasons.\n"
                "2. **Cancellation risk:** the same form. The result shows a risk band and the action to take. A person makes the final call.\n"
                "3. **Compare scenarios:** change one thing at a time to see its effect.\n"
                "4. **AI Support:** ask policy questions or use the FAQ below. It answers only from the saved policies.")
    st.subheader("Frequently asked questions")
    for doc, (question, text) in FAQ.items():
        with st.expander(question):
            st.write(text)
            st.caption(f"Policy {doc}")

st.markdown('<div class="foot">Zomato Order Intelligence · capstone project · synthetic data</div>', unsafe_allow_html=True)