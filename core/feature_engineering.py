"""
Feature engineering for the tree-based forecasting models (LightGBM, CatBoost). These models do not understand time natively, so the raw
demand series is converted into a supervised-learning table using lag features, rolling statistics and calendar features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Lag steps (in periods) used to build autoregressive features.
DEFAULT_LAGS = (1, 2, 3, 7, 14, 28)
# Rolling-window sizes (in periods) used to build trend/volatility features.
DEFAULT_ROLLING_WINDOWS = (7, 14, 28)


def build_feature_table(series: pd.Series, lags=DEFAULT_LAGS,
                         windows=DEFAULT_ROLLING_WINDOWS) -> pd.DataFrame:
    """Turn a demand series into a supervised-learning feature table.

    Each row corresponds to one time period and contains:
      - lag_k: demand value k periods ago, for each k in `lags`
      - rollmean_w / rollstd_w: rolling mean/std over the previous w periods (computed using only past data to avoid leakage)
      - calendar features: day of week, day of month, month, is_weekend
      - target: the demand value to be predicted for that period

    Rows with insufficient history to compute all lag features (the first `max(lags)` rows) are dropped, since they contain NaNs.

    Args:
        series: the demand time series (DatetimeIndex).
        lags: lag steps to use as features.
        windows: rolling window sizes to use as features.

    Returns:
        A DataFrame with feature columns + a `target` column, indexed by the same dates as `series` (minus the initial warm-up rows).
    """
    df = pd.DataFrame({"target": series.astype(float)})

    for lag in lags:
        df[f"lag_{lag}"] = df["target"].shift(lag)

    for window in windows:
        # shift(1) ensures the window only looks at strictly past values.
        shifted = df["target"].shift(1)
        df[f"rollmean_{window}"] = shifted.rolling(window).mean()
        df[f"rollstd_{window}"] = shifted.rolling(window).std()

    idx = df.index
    df["dow"] = idx.dayofweek
    df["day"] = idx.day
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    df = df.dropna()
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (everything except target)."""
    return [c for c in df.columns if c != "target"]
