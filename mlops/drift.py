import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.report import md_table

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURE = {"prep_time_min"}            # excluded in the Part B leakage register
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _shares(counts):
    s = counts / counts.sum()
    return np.where(s == 0, EPS, s)


def _psi(expected, actual):
    e, a = _shares(expected), _shares(actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, act):
    ref = pd.Series(ref).dropna().to_numpy(float)
    act = pd.Series(act).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))      # duplicate edges dropped
    inner = edges[1:-1]
    bins = len(inner) + 1
    if bins == 1:
        return 0.0, 1                                                # single bin: PSI is 0 by definition
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=bins)
    a = np.bincount(np.searchsorted(inner, act, side="right"), minlength=bins)
    return _psi(r.astype(float), a.astype(float)), bins


def weather_counts(s):
    s = s.fillna("missing")
    return np.array([(s == c).sum() for c in WEATHER_CATS], dtype=float)


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def compare(ref, act):
    rows = []
    for col in NUMERIC_INPUTS:
        stat = ks_2samp(ref[col].dropna(), act[col].dropna())
        psi, bins = psi_numeric(ref[col], act[col])
        rows.append({"input": col + (" (not a model feature)" if col in NOT_MODEL_FEATURE else ""),
                     "KS statistic": round(float(stat.statistic), 4), "KS p-value": f"{stat.pvalue:.3g}",
                     "PSI": round(psi, 4), "bins used": bins, "flag": flag(psi)})
    psi_w = _psi(weather_counts(ref["weather"]), weather_counts(act["weather"]))
    rows.append({"input": "weather (clear, rain, heavy_rain, missing)", "KS statistic": "n/a", "KS p-value": "n/a",
                 "PSI": round(psi_w, 4), "bins used": 4, "flag": flag(psi_w)})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42):
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    current = int((s["weather"] == "heavy_rain").sum())
    candidates = s.index[s["weather"] != "heavy_rain"].to_numpy()       # includes rows with missing weather
    chosen = np.random.default_rng(seed).choice(candidates, size=target - current, replace=False)
    s.loc[chosen, "weather"] = "heavy_rain"
    return s, current, target, len(chosen)


if __name__ == "__main__":
    ref, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted, before, target, relabelled = shifted_copy(test)
    assert int((shifted["weather"] == "heavy_rain").sum()) == target
    print(f"heavy_rain in the test set: {before} of {len(test)}; relabelled {relabelled} rows to reach {target} (25 percent)")

    t_a, t_b = compare(ref, test), compare(ref, shifted)
    print("\n(a) reference (train.csv) vs test.csv"); print(t_a.to_string(index=False))
    print("\n(b) reference vs shifted copy of test.csv"); print(t_b.to_string(index=False))
    assert (t_a["PSI"] <= 0.2).all(), "unshifted comparison shows PSI above 0.2"
    assert float(t_b.loc[t_b["input"] == "distance_km", "PSI"].iloc[0]) > 0.2, "shift not detected"
    print("\nchecks passed: no PSI above 0.2 without the shift; distance_km PSI above 0.2 with it")

    with open("reports/partE_b_drift.md", "w", encoding="utf-8") as f:
        f.write("## Drift detection (reference: data/train.csv)\n\n"
                "Two-sample Kolmogorov-Smirnov test and Population Stability Index (10 bins at the reference quantiles, duplicate edges dropped, "
                "1e-4 for empty bins). PSI below 0.1: no drift; 0.1 to 0.2: monitor; above 0.2: significant drift. "
                "Missing values are ignored for numeric inputs; for weather, missing is its own category.\n\n")
        f.write("### (a) test.csv against the reference\n\n" + md_table(t_a) + "\n\n")
        f.write(f"### (b) shifted copy of test.csv (distance_km + 4; {relabelled} rows relabelled heavy_rain so that it makes up 25 percent, {target} of {len(test)} rows)\n\n" + md_table(t_b) + "\n")
    print("wrote reports/partE_b_drift.md")