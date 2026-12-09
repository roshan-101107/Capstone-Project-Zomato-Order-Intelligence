import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import build_features  # noqa: F401  (needed to load the pipelines)
from src.modeling import rmse

ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
CHECK_CONSTANT = ["restaurant_id", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]
EXPECTED_FEATURES = {"eta": 30, "cancel": 35}      # columns each saved pipeline produces before its model


def _line(check, ok, detail):
    return {"check": check, "ok": bool(ok), "detail": detail}


def data_quality_gate(train, min_minority=0.05):
    out = []
    y = train["cancelled"]
    out.append(_line("cancelled is a binary target", (not y.isna().any()) and set(y.unique()) <= {0, 1},
                     f"values {sorted(y.dropna().unique().tolist())}"))
    share = float(min(y.mean(), 1 - y.mean()))
    out.append(_line(f"minority-class share >= {min_minority:.0%}", share >= min_minority, f"share {share:.4f}"))
    constant = [c for c in CHECK_CONSTANT if train[c].nunique(dropna=True) <= 1]
    out.append(_line("no constant feature", not constant, f"constant: {constant}" if constant else "none"))
    for name, path in [("eta", ETA_PATH), ("cancel", CANCEL_PATH)]:
        X = np.asarray(joblib.load(path)[:-1].transform(train), dtype=float)
        n_nan = int(np.isnan(X).sum())
        out.append(_line(f"{name}: no missing values after the pipeline's imputation", n_nan == 0, f"{n_nan} missing cells"))
        out.append(_line(f"{name}: expected feature count", X.shape[1] == EXPECTED_FEATURES[name],
                         f"{X.shape[1]} found, {EXPECTED_FEATURES[name]} expected"))
    return out


def model_gate(train, test):
    out = []
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    baseline = rmse(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
    model_rmse = rmse(test["delivery_time_min"], eta.predict(test))
    gain = 1 - model_rmse / baseline
    out.append(_line("ETA test RMSE at least 30% below the baseline", gain >= 0.30,
                     f"RMSE {model_rmse:.3f} vs baseline {baseline:.3f} ({gain:.1%} lower)"))
    proba = cancel.predict_proba(test)[:, 1]
    has_nan = bool(np.isnan(proba).any())
    out.append(_line("predicted probabilities contain no NaN", not has_nan, "NaN found" if has_nan else "none"))
    if not has_nan:
        pr, pos = average_precision_score(test["cancelled"], proba), float(test["cancelled"].mean())
        out.append(_line("cancel-risk PR-AUC at least twice the positive rate", pr >= 2 * pos,
                         f"PR-AUC {pr:.4f} vs 2 x {pos:.4f} = {2 * pos:.4f}"))
    return out


def output_gate(test):
    out = []
    threshold = float(json.load(open(THRESHOLD_PATH))["threshold"])
    proba = joblib.load(CANCEL_PATH).predict_proba(test)[:, 1]
    flags = set((proba >= threshold).astype(int).tolist())
    out.append(_line("cancel-risk labels are only 0 or 1", flags <= {0, 1}, f"labels {sorted(flags)}"))
    eta = joblib.load(ETA_PATH).predict(test)
    out.append(_line("ETA predictions are all positive", bool((eta > 0).all()), f"minimum {eta.min():.2f}"))
    return out


def run_all(train, test, min_minority=0.05):
    return {"data-quality gate": data_quality_gate(train, min_minority),
            "model gate": model_gate(train, test),
            "output gate": output_gate(test)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=0.05)
    ap.add_argument("--break-column", default=None, help="demo: make this training column constant")
    args = ap.parse_args()

    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    if args.break_column:
        train = train.copy()
        train[args.break_column] = train[args.break_column].median()
        print(f"DEMO: column {args.break_column} replaced by a constant in a copy of the training data")

    failed = False
    for gate, lines in run_all(train, test, args.min_minority).items():
        ok = all(l["ok"] for l in lines)
        failed |= not ok
        print(f"\n{gate}: {'PASS' if ok else 'FAIL'}")
        for l in lines:
            print(f"  [{'pass' if l['ok'] else 'FAIL'}] {l['check']} -> {l['detail']}")
    print("\nRESULT:", "FAILED" if failed else "ALL GATES PASSED")
    sys.exit(1 if failed else 0)