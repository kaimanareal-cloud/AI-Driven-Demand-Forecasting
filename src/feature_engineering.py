"""Feature engineering utilities for demand forecasting."""

import numpy as np
import pandas as pd


def create_features(df):
    """Create leakage-safe time, lag, rolling, price, and macro features."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "month" not in df:
        df["month"] = df["date"].dt.to_period("M")
    elif not pd.api.types.is_period_dtype(df["month"]):
        df["month"] = pd.PeriodIndex(df["month"], freq="M")

    df = df.sort_values(["item_id", "date"]).reset_index(drop=True)
    group = df.groupby("item_id", group_keys=False)

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month_num"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = group["sales"].shift(lag)

    shifted_sales = group["sales"].shift(1)
    df["rolling_mean_7"] = shifted_sales.groupby(df["item_id"]).rolling(7).mean().reset_index(level=0, drop=True)
    df["rolling_mean_28"] = shifted_sales.groupby(df["item_id"]).rolling(28).mean().reset_index(level=0, drop=True)
    df["rolling_std_7"] = shifted_sales.groupby(df["item_id"]).rolling(7).std().reset_index(level=0, drop=True)
    df["rolling_std_28"] = shifted_sales.groupby(df["item_id"]).rolling(28).std().reset_index(level=0, drop=True)

    if "sell_price" in df:
        df["sell_price"] = group["sell_price"].ffill().bfill()
        df["price_change"] = group["sell_price"].pct_change().replace([np.inf, -np.inf], np.nan)
        shifted_price = group["sell_price"].shift(1)
        df["price_rolling_mean"] = shifted_price.groupby(df["item_id"]).rolling(7).mean().reset_index(level=0, drop=True)
    else:
        df["sell_price"] = 0.0
        df["price_change"] = 0.0
        df["price_rolling_mean"] = 0.0

    for col, out_col in [
        ("cpi", "inflation_rate"),
        ("retail_sales_total", "retail_growth"),
        ("disposable_income", "income_growth"),
    ]:
        if col in df:
            monthly = df[["month", col]].drop_duplicates("month").sort_values("month")
            monthly[out_col] = monthly[col].pct_change()
            df = df.merge(monthly[["month", out_col]], on="month", how="left")
        else:
            df[out_col] = 0.0

    df = df.replace([np.inf, -np.inf], np.nan)
    required_columns = ["item_id", "date", "sales"] + get_feature_columns(df)
    return df.dropna(subset=required_columns).reset_index(drop=True)


def get_feature_columns(df):
    preferred = [
        "sell_price",
        "day_of_week",
        "month_num",
        "week_of_year",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
        "rolling_std_7",
        "rolling_std_28",
        "price_change",
        "price_rolling_mean",
        "cpi",
        "retail_sales_total",
        "disposable_income",
        "inflation_rate",
        "retail_growth",
        "income_growth",
    ]
    return [col for col in preferred if col in df.columns]
