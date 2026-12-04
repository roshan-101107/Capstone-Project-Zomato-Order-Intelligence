import pandas as pd
import numpy as np 
from scipy import stats


def build_merged(train_imp):
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])

    merged = train_imp.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    assert (merged["_merge_restaurant"] != "left_only").all(), "unmatched restaurant"

    merged = merged.merge(
        customers, on="customer_id", how="left", indicator="_merge_customer"
    )
    assert (merged["_merge_customer"] != "left_only").all(), "unmatched customer"

    return merged


def city_weather_table(merged):
    return (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery=("delivery_time_min", "mean"),
            orders=("order_id", "count"),
            cancel_rate=("cancelled", "mean"),
        )
        .reset_index()
    )


def late_share_by_city(merged):
    late = merged["delivery_time_min"] > 60
    return (late.groupby(merged["city"]).mean() * 100).reset_index(name="pct_over_60")





def numpy_tables(merged):
    delivery = merged["delivery_time_min"].to_numpy()
    city = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()

    cities = np.unique(city)
    weathers = np.unique(weather)

    city_mask = city[:, None] == cities[None, :]
    weather_mask = weather[:, None] == weathers[None, :]

    late = delivery > 60
    pct_late = (city_mask & late[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100

    sums = (city_mask * delivery[:, None]).T @ weather_mask
    counts = city_mask.T.astype(float) @ weather_mask
    mean_matrix = sums / counts

    return cities, weathers, pct_late, mean_matrix

def skewness_table(merged):
    rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        values = merged[col]
        rows.append(
            {
                "column": col,
                "skew_before_log": values.skew(),
                "skew_after_log": np.log1p(values).skew(),
            }
        )
    return pd.DataFrame(rows)


def top_correlations(merged, target="delivery_time_min", top_n=3):
    numeric = merged.select_dtypes(include="number")
    drop_cols = [target, "order_id", "customer_id", "restaurant_id"]
    numeric = numeric.drop(columns=[c for c in drop_cols if c in numeric.columns])
    corr = numeric.corrwith(merged[target])
    order = corr.abs().sort_values(ascending=False).index[:top_n]
    return corr[order].reset_index().rename(columns={"index": "feature", 0: "correlation"})

def data_quality_table(raw):
    from src.cleaning import remove_duplicates, standardise_strings, correct_types

    df = remove_duplicates(raw)
    std = standardise_strings(df)
    typed = correct_types(std)

    zero_items = int((df["items"] == 0).sum())
    neg_dist = int((df["distance_km"] < 0).sum())
    impossible = int(((df["items"] == 0) | (df["distance_km"] < 0)).sum())

    weather_na = df["weather"].astype(str).str.strip() == "NA"
    incomplete = (
        df[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
        | df["weather"].isna()
        | weather_na
    )

    slash_dates = int(df["order_ts"].astype(str).str.contains("/").sum())
    bad_city = int((df["city"] != std["city"]).sum())
    text_values = int(df["order_value_inr"].astype(str).str.contains("INR").sum())

    outside = (typed["order_ts"] < pd.Timestamp("2026-01-01 00:00")) | (
        typed["order_ts"] > pd.Timestamp("2026-04-30 23:59")
    )
    future = typed["order_ts"] > pd.Timestamp.now()

    rows = [
        {
            "dimension": "accuracy",
            "defect": f"{zero_items} orders with 0 items, {neg_dist} with negative distance",
            "rows_affected": impossible,
            "fixed_in": "cleaning step 4",
        },
        {
            "dimension": "completeness",
            "defect": f"missing distance, prep time, rider load or weather; {int(weather_na.sum())} with text NA",
            "rows_affected": int(incomplete.sum()),
            "fixed_in": "cleaning step 2 (NA) and imputation",
        },
        {
            "dimension": "consistency",
            "defect": f"{slash_dates} day-first dates, {bad_city} city spelling/case issues, {text_values} order values stored as text",
            "rows_affected": slash_dates + bad_city + text_values,
            "fixed_in": "cleaning steps 2 and 3",
        },
        {
            "dimension": "timeliness",
            "defect": "timestamps outside 1 Jan to 30 Apr 2026 or in the future",
            "rows_affected": int((outside | future).sum()),
            "fixed_in": "none needed",
        },
    ]
    return pd.DataFrame(rows)

def test_rain_vs_clear(train_imp):
    clear = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    clear_s = clear.sample(500, random_state=42)
    rain_s = rain.sample(500, random_state=42)

    p_clear = stats.shapiro(clear_s).pvalue
    p_rain = stats.shapiro(rain_s).pvalue
    both_normal = (p_clear > 0.05) and (p_rain > 0.05)

    if both_normal:
        name = "independent two-sample t-test"
        result = stats.ttest_ind(clear_s, rain_s)
    else:
        name = "Mann-Whitney U test"
        result = stats.mannwhitneyu(clear_s, rain_s)

    return {
        "shapiro_p_clear": p_clear,
        "shapiro_p_rain": p_rain,
        "both_normal": both_normal,
        "test_used": name,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "mean_clear": float(clear_s.mean()),
        "mean_rain": float(rain_s.mean()),
        "significant": bool(result.pvalue < 0.05),
    }

def test_city_means(train_imp, use_anova):
    groups = [
        g["delivery_time_min"].to_numpy()
        for _, g in train_imp.groupby("city")
    ]
    if use_anova:
        name = "one-way ANOVA"
        result = stats.f_oneway(*groups)
    else:
        name = "Kruskal-Wallis"
        result = stats.kruskal(*groups)

    means = train_imp.groupby("city")["delivery_time_min"].mean().round(3).to_dict()
    return {
        "test_used": name,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "city_means": means,
        "significant": bool(result.pvalue < 0.05),
    }

def test_payment_vs_cancel(train_imp):
    observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2, p_value, dof, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(
        expected, index=observed.index, columns=observed.columns
    ).round(2)
    return {
        "observed": observed,
        "expected": expected,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
    }

def confidence_interval_mean(train_imp):
    x = train_imp["delivery_time_min"]
    n = len(x)
    mean = x.mean()
    s = x.std(ddof=1)
    margin = 1.96 * s / np.sqrt(n)
    return {
        "n": n,
        "mean": float(mean),
        "std": float(s),
        "margin": float(margin),
        "ci_low": float(mean - margin),
        "ci_high": float(mean + margin),
    }