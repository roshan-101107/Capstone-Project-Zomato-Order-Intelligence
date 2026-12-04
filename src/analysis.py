import pandas as pd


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

import numpy as np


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