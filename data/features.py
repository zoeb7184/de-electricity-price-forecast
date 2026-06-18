"""
data/features.py
------------------
Shared feature engineering, used identically at training time and at
prediction/serving time. Keeping this logic in one module (rather than
duplicating it between a training script and the API) avoids train/serve
skew -- a common, sneaky source of bugs in real ML systems where the
features used to train a model don't quite match what's computed in
production.
"""

import numpy as np
import pandas as pd

LAG_HOURS = [1, 2, 3, 24, 48, 168]  # 1-3h, 1 day, 2 days, 1 week
ROLLING_WINDOWS = [24, 168]  # 1 day, 1 week


def add_calendar_features(df: pd.DataFrame, datetime_col: str = "datetime") -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[datetime_col])
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.dayofyear

    # Cyclical encodings so the model sees hour 23 and hour 0 as close,
    # not maximally far apart as a raw integer would imply.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame, target_col: str = "day_ahead_price"
) -> pd.DataFrame:
    df = df.copy().sort_values("datetime").reset_index(drop=True)

    for lag in LAG_HOURS:
        df[f"{target_col}_lag_{lag}h"] = df[target_col].shift(lag)

    for window in ROLLING_WINDOWS:
        df[f"{target_col}_roll_mean_{window}h"] = (
            df[target_col].shift(1).rolling(window=window, min_periods=max(1, window // 2)).mean()
        )
        df[f"{target_col}_roll_std_{window}h"] = (
            df[target_col].shift(1).rolling(window=window, min_periods=max(1, window // 2)).std()
        )
    return df


def add_renewable_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derived features capturing renewable share of supply, which is the
    single biggest structural driver of German day-ahead price behaviour
    (more renewables -> lower, sometimes negative, prices).
    """
    df = df.copy()
    if {"wind_onshore", "solar", "total_load"}.issubset(df.columns):
        renewable_supply = df["wind_onshore"].fillna(0) + df["solar"].fillna(0)
        df["renewable_share"] = (renewable_supply / df["total_load"].replace(0, np.nan)).clip(0, 2)
        df["residual_load"] = df["total_load"] - renewable_supply
    return df


def build_feature_frame(
    df: pd.DataFrame, target_col: str = "day_ahead_price", dropna: bool = True
) -> pd.DataFrame:
    """
    Full feature pipeline: calendar + lag/rolling + renewable features.
    Returns a dataframe ready for model training (or, with dropna=False,
    for inspection/serving where the caller handles missing lag values
    explicitly -- e.g. at the start of a forecast horizon).
    """
    df = add_calendar_features(df)
    df = add_renewable_features(df)
    df = add_lag_and_rolling_features(df, target_col=target_col)

    if dropna:
        df = df.dropna().reset_index(drop=True)
    return df


def get_feature_columns(target_col: str = "day_ahead_price") -> list:
    """The exact, ordered list of feature columns the model expects.
    Defined once here so training and serving can never silently drift apart."""
    calendar = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "month"]
    renewable = ["renewable_share", "residual_load", "total_load", "wind_onshore", "solar"]
    lags = [f"{target_col}_lag_{lag}h" for lag in LAG_HOURS]
    rolling = []
    for window in ROLLING_WINDOWS:
        rolling += [f"{target_col}_roll_mean_{window}h", f"{target_col}_roll_std_{window}h"]
    return calendar + renewable + lags + rolling
