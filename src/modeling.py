import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import build_features

NUMERIC = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "is_peak", "hour_sin", "hour_cos", "restaurant_freq",
    "rating", "avg_prep_min", "price_tier", "dist_x_rain",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

LOG_PATH = "experiments/experiment_log.csv"
LOG_COLS = [
    "run_id", "model", "data_version", "params_json", "cv_rmse_mean",
    "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
]


def make_pipeline(model, freq_counts, linear):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    encoder = OneHotEncoder(
        drop="first" if linear else None,
        handle_unknown="ignore",
        sparse_output=False,
    )
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", encoder),
    ])
    prep = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", prep),
        ("model", model),
    ])


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def eta_split(train):
    tr, va = train_test_split(train, test_size=0.2, random_state=42)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def data_version(path="data/train.csv"):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def log_run(run_id, model, params, cv_mean, cv_std, val_rmse, notes="", test=None):
    os.makedirs("experiments", exist_ok=True)
    row = {
        "run_id": run_id,
        "model": model,
        "data_version": data_version(),
        "params_json": json.dumps(params, default=str),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse,
        "test_rmse": test["rmse"] if test else "",
        "test_mae": test["mae"] if test else "",
        "test_r2": test["r2"] if test else "",
        "notes": notes,
    }
    if os.path.exists(LOG_PATH):
        log = pd.read_csv(LOG_PATH, dtype=str).fillna("")
        log = log[log["run_id"] != run_id]
    else:
        log = pd.DataFrame(columns=LOG_COLS)
    log = pd.concat([log, pd.DataFrame([row]).astype(str)], ignore_index=True)
    log[LOG_COLS].to_csv(LOG_PATH, index=False)