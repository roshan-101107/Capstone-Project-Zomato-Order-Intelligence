from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RESTAURANTS_PATH = Path(__file__).resolve().parent.parent / "data" / "restaurants.csv"


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df, freq_counts):
    df = df.copy()

    # (a) attach restaurant details
    df = df.merge(_restaurants(), on="restaurant_id", how="left")

    # (b) hour and peak-hour flag
    ts = pd.to_datetime(df["order_ts"])
    df["hour"] = ts.dt.hour
    df["is_peak"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(int)

    # (c) cyclical hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # (d) frequency encoding of restaurant_id (unseen id gets 0)
    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # (e) interaction and binned features
    df["is_rain"] = df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    df["dist_x_rain"] = df["distance_km"] * df["is_rain"]
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 2, 5, 10, np.inf],
        labels=["0-2km", "2-5km", "5-10km", "10km+"],
    ).astype(object)

    return df