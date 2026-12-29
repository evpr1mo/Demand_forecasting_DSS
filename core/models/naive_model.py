"""
Seasonal-naive / Croston baseline model.

Two lightweight, well-established forecasting methods are combined here:
  - Seasonal-naive: repeats the value from one seasonal cycle ago. A strong, hard-to-beat baseline for smooth/seasonal
    demand and cheap to compute (sanity-check candidate in the adaptive selection process).
  - Croston's method: the classic approach for intermittent demand, which separately smooths the non-zero demand size and the interval
    between non-zero periods, then divides one by the other to get a rate-based forecast. Used automatically
    for intermittent/lumpy series where ML models struggle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.models.base_model import BaseForecastModel


def _croston_forecast(values: np.ndarray, alpha: float = 0.1) -> float:
    """Compute a single-step Croston forecast (constant for all future steps)."""
    non_zero_idx = np.flatnonzero(values != 0)
    if len(non_zero_idx) == 0:
        return 0.0

    # Initialize with the first non-zero observation.
    z = values[non_zero_idx[0]]          # demand size estimate
    p = non_zero_idx[0] + 1 if non_zero_idx[0] > 0 else 1  # interval estimate
    last_idx = non_zero_idx[0]

    for idx in non_zero_idx[1:]:
        interval = idx - last_idx
        z = alpha * values[idx] + (1 - alpha) * z
        p = alpha * interval + (1 - alpha) * p
        last_idx = idx

    return float(z / p) if p > 0 else 0.0


class NaiveModel(BaseForecastModel):
    name = "SeasonalNaive/Croston"

    def __init__(self, seasonal_period: int = 7, use_croston: bool | None = None):
        self._period = seasonal_period
        self._use_croston = use_croston
        self._history: pd.Series | None = None

    def fit(self, train_series: pd.Series) -> "NaiveModel":
        self._history = train_series.copy()
        if self._use_croston is None:
            zero_share = (train_series.values == 0).mean()
            self._use_croston = zero_share > 0.3  # auto-detect intermittency
        return self

    def predict(self, horizon: int) -> pd.Series:
        if self._history is None:
            raise RuntimeError("Model must be fit before predict().")

        freq = pd.infer_freq(self._history.index) or "D"
        future_index = pd.date_range(
            self._history.index[-1], periods=horizon + 1, freq=freq
        )[1:]

        if self._use_croston:
            rate = _croston_forecast(self._history.values.astype(float))
            values = np.full(horizon, max(rate, 0.0))
        else:
            # Repeat the last full seasonal cycle, cycling if horizon > period.
            history_values = self._history.values.astype(float)
            n = len(history_values)
            last_cycle = history_values[max(n - self._period, 0):]
            if len(last_cycle) == 0:
                last_cycle = history_values[-1:]
            values = np.array(
                [max(last_cycle[i % len(last_cycle)], 0.0) for i in range(horizon)]
            )

        return pd.Series(values, index=future_index, name="forecast")
