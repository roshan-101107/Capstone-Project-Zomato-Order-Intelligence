import hashlib
import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.rag import answer
from guardrails.input_guard import BLOCK_MESSAGE, check_input, harmful_check
from guardrails.output_guard import sanitize_output
from mlops.monitoring import log_prediction, metrics
from src.features import build_features  # noqa: F401  (needed to unpickle the pipelines)
from src.modeling import CATEGORICAL, NUMERIC

INPUT_FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                "rider_load", "weather", "payment_mode", "promo_used"]
ETA_HALF_WIDTH = 6.9   # 80 percent interval half-width: 1.28 x cross-validated RMSE 5.41


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:8]


@asynccontextmanager
async def lifespan(app):
    app.state.eta = joblib.load("models/eta_pipeline.joblib")
    app.state.cancel = joblib.load("models/cancel_pipeline.joblib")
    app.state.threshold = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    app.state.versions = {"eta": "eta-" + _sha("models/eta_pipeline.joblib"),
                          "cancel": "cancel-" + _sha("models/cancel_pipeline.joblib")}
    yield


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)          # required: the ETA model is unreliable without it
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def _valid_ts(cls, v):
        try:
            pd.to_datetime(v)
        except Exception:
            raise ValueError("order_ts must be a date-time such as 2026-03-14 19:30")
        return v


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(req):
    return pd.DataFrame([req.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    s = request.app.state
    return {"models": {"eta": {"name": "Lasso regression pipeline", "version": s.versions["eta"]},
                       "cancel_risk": {"name": "XGBoost classifier pipeline", "version": s.versions["cancel"],
                                       "threshold": s.threshold}},
            "request_fields": INPUT_FIELDS,
            "numeric_model_features": NUMERIC,
            "categorical_model_features": CATEGORICAL}


@app.post("/predict/eta")
def predict_eta(req: OrderRequest, request: Request):
    t0 = time.perf_counter()
    s = request.app.state
    try:
        eta = float(s.eta.predict(_frame(req))[0])
    except Exception:
        metrics.record((time.perf_counter() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed")
    ms = (time.perf_counter() - t0) * 1000
    metrics.record(ms)
    log_prediction(s.versions["eta"], "/predict/eta", round(eta, 3), 0.8, ms)
    return {"eta_minutes": eta, "model_version": s.versions["eta"],
            "interval_80pct": [round(eta - ETA_HALF_WIDTH, 1), round(eta + ETA_HALF_WIDTH, 1)]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest, request: Request):
    t0 = time.perf_counter()
    s = request.app.state
    try:
        p = float(s.cancel.predict_proba(_frame(req))[0, 1])
    except Exception:
        metrics.record((time.perf_counter() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed")
    flag = int(p >= s.threshold)
    ms = (time.perf_counter() - t0) * 1000
    metrics.record(ms)
    metrics.record_flag(flag)
    log_prediction(s.versions["cancel"], "/predict/cancel-risk", flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": s.threshold,
            "model_version": s.versions["cancel"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    t0 = time.perf_counter()
    q = req.question
    gi = check_input(q)
    hc = harmful_check(q)
    guard = {"input_blocked": gi["blocked"], "level1_flagged": gi["level1"]["flagged"],
             "level2_attack": gi["level2"]["attack"], "harmful_category": hc["category"],
             "harmful_action": hc["action"]}
    if gi["blocked"]:
        out = {"answer": BLOCK_MESSAGE, "refused": True, "sources": []}
    elif hc["category"] == "self-harm":
        out = {"answer": hc["message"], "refused": False, "sources": []}
    elif hc["category"] != "none":
        out = {"answer": hc["message"], "refused": True, "sources": []}
    else:
        r = answer(q)
        out = {"answer": sanitize_output(r["answer"]), "refused": r["refused"], "sources": r["sources"]}
        guard["top_similarity"] = r["top_similarity"]
    ms = (time.perf_counter() - t0) * 1000
    metrics.record(ms)
    log_prediction("support-v1", "/support/ask", "refused" if out["refused"] else "answered", None, ms)
    return {**out, "guardrails": guard}