"""
Time-series characterization ("sensors") for the adaptive DSS.

This module extracts the statistical fingerprint of a demand series that
`model_selector.py` uses to decide which forecasting model is likely to
perform well.

Features extracted:
  - volatility (coefficient of variation, CV)
  - intermittency (ADI, CV^2, Syntetos-Boylan demand-pattern class)
  - seasonality strength and trend strength (STL-based, Wang/Hyndman formula)
  - series length (in periods and in estimated seasonal cycles)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from config.settings import (
    PATTERN_SMOOTH, PATTERN_ERRATIC, PATTERN_INTERMITTENT, PATTERN_LUMPY,
)

# Syntetos & Boylan (2005) classification thresholds.
ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49


@dataclass
class TimeSeriesFeatures:
    """Container for all extracted characteristics of a demand series."""
    n_periods: int
    n_zero_periods: int
    mean_demand: float
    cv: float                 # coefficient of variation of demand
    adi: float                # average demand interval (for intermittency)
    cv2: float                # squared coefficient of variation of *non-zero* demand
    demand_pattern: str        # smooth / erratic / intermittent / lumpy
    seasonal_period: int       # inferred seasonal period used for STL
    seasonality_strength: float  # 0..1, higher = stronger seasonality
    trend_strength: float        # 0..1, higher = stronger trend
    n_seasonal_cycles: float     # how many full seasonal cycles are in history

    def as_dict(self) -> dict:
        return asdict(self)


def _infer_seasonal_period(series: pd.Series) -> int:
    """Infer a plausible seasonal period from the index frequency.

    Falls back sensibly when the index frequency is not set, so the
    function never raises for irregular-but-daily-like data.
    """
    freq = pd.infer_freq(series.index)
    if freq is None:
        return 7  # sensible default: weekly seasonality for daily data
    freq = freq.upper()
    if freq.startswith("D"):
        return 7
    if freq.startswith("W"):
        return 52
    if freq.startswith("M"):
        return 12
    return 7


def _compute_intermittency(series: pd.Series) -> tuple[float, float, str]:
    """Compute ADI, CV^2 and the Syntetos-Boylan demand pattern label."""
    values = series.values.astype(float)
    non_zero_mask = values != 0
    n_non_zero = int(non_zero_mask.sum())

    if n_non_zero == 0:
        return np.inf, 0.0, PATTERN_INTERMITTENT

    adi = len(values) / n_non_zero
    non_zero_values = values[non_zero_mask]
    mean_nz = non_zero_values.mean()
    std_nz = non_zero_values.std(ddof=0)
    cv2 = (std_nz / mean_nz) ** 2 if mean_nz != 0 else 0.0

    if adi < ADI_THRESHOLD and cv2 < CV2_THRESHOLD:
        pattern = PATTERN_SMOOTH
    elif adi < ADI_THRESHOLD and cv2 >= CV2_THRESHOLD:
        pattern = PATTERN_ERRATIC
    elif adi >= ADI_THRESHOLD and cv2 < CV2_THRESHOLD:
        pattern = PATTERN_INTERMITTENT
    else:
        pattern = PATTERN_LUMPY

    return float(adi), float(cv2), pattern


def _compute_seasonality_and_trend_strength(series: pd.Series, period: int) -> tuple[float, float]:
    """Decompose the series with STL and compute strength scores.

    Uses the formulation from Wang, Smith & Hyndman (2006):
        F_seasonal = max(0, 1 - Var(resid) / Var(seasonal + resid))
        F_trend    = max(0, 1 - Var(resid) / Var(trend + resid))
    """
    if len(series) < 2 * period + 1:
        # Not enough history to decompose reliably.
        return 0.0, 0.0

    # STL requires a strictly positive-length series with no NaNs.
    clean = series.astype(float).fillna(0.0)
    try:
        stl_result = STL(clean, period=period, robust=True).fit()
    except Exception:
        return 0.0, 0.0

    resid = stl_result.resid
    seasonal = stl_result.seasonal
    trend = stl_result.trend

    var_resid = np.var(resid)
    var_season_resid = np.var(seasonal + resid)
    var_trend_resid = np.var(trend + resid)

    seasonality_strength = max(0.0, 1 - var_resid / var_season_resid) if var_season_resid > 0 else 0.0
    trend_strength = max(0.0, 1 - var_resid / var_trend_resid) if var_trend_resid > 0 else 0.0

    return float(min(seasonality_strength, 1.0)), float(min(trend_strength, 1.0))


def extract_features(series: pd.Series) -> TimeSeriesFeatures:
    """Compute the full feature set the adaptive model selector relies on."""
    values = series.values.astype(float)
    n_periods = len(values)
    n_zero = int((values == 0).sum())
    mean_demand = float(values.mean()) if n_periods else 0.0
    std_demand = float(values.std(ddof=0)) if n_periods else 0.0
    cv = (std_demand / mean_demand) if mean_demand != 0 else float("inf")

    adi, cv2, pattern = _compute_intermittency(series)
    period = _infer_seasonal_period(series)
    seasonality_strength, trend_strength = _compute_seasonality_and_trend_strength(series, period)
    n_cycles = n_periods / period if period else 0.0

    return TimeSeriesFeatures(
        n_periods=n_periods,
        n_zero_periods=n_zero,
        mean_demand=mean_demand,
        cv=float(cv),
        adi=adi,
        cv2=cv2,
        demand_pattern=pattern,
        seasonal_period=period,
        seasonality_strength=seasonality_strength,
        trend_strength=trend_strength,
        n_seasonal_cycles=float(n_cycles),
    )
