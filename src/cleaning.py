import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_raw_orders():
    return pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])


def missing_cells(df):
    cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    return int(df[cols].isna().sum().sum())


def remove_duplicates(df):
    return df.drop_duplicates(keep="first")

def standardise_strings(df):
    df = df.copy()
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].str.strip()
    df["weather"] = df["weather"].replace("NA", np.nan)
    return df

def correct_types(df):
    df = df.copy()

    # order value: remove "INR" and commas, then make it a number
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # order time: two formats, each parsed with its own format string
    ts = df["order_ts"].astype(str).str.strip()
    is_day_first = ts.str.contains("/")
    day_first = pd.to_datetime(ts.where(is_day_first), format="%d/%m/%Y %H:%M")
    year_first = pd.to_datetime(ts.where(~is_day_first), format="%Y-%m-%d %H:%M")
    df["order_ts"] = day_first.fillna(year_first)

    return df

def remove_impossible_values(df):
    bad_items = df["items"] == 0
    bad_distance = df["distance_km"] < 0
    return df[~(bad_items | bad_distance)].copy()

def clean_orders(df):
    log = [{"step": "raw file", "rows": len(df), "missing": missing_cells(df)}]

    steps = [
        ("step 1: remove duplicates", remove_duplicates),
        ("step 2: standardise strings", standardise_strings),
        ("step 3: correct types", correct_types),
        ("step 4: remove impossible values", remove_impossible_values),
    ]

    for name, func in steps:
        df = func(df)
        log.append({"step": name, "rows": len(df), "missing": missing_cells(df)})

    return df, log


def assert_clean(df):
    assert df.duplicated().sum() == 0, "duplicate rows remain"
    assert set(df["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, "city values are wrong"
    assert (df["items"] >= 1).all(), "items below 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "distance not positive"
    assert df["order_ts"].notna().all(), "some order_ts not parsed"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "date before window"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "date after window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"

def split_orders(df):
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["cancelled"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test):
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()
    for part in (train, test):
        part["is_value_outlier"] = (
            (part["order_value_inr"] < low) | (part["order_value_inr"] > high)
        ).astype(int)

    return train, test, low, high

def impute_train_test(train, test):
    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    fill_values = {col: train[col].median() for col in numeric_cols}
    fill_values["weather"] = train["weather"].mode()[0]

    train_imp = train.fillna(fill_values)
    test_imp = test.fillna(fill_values)

    check_cols = numeric_cols + ["weather"]
    assert train_imp[check_cols].isna().sum().sum() == 0, "train still has missing values"
    assert test_imp[check_cols].isna().sum().sum() == 0, "test still has missing values"

    return train_imp, test_imp, fill_values