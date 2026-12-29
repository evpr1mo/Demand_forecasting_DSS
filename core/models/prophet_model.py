"""
Prophet-based forecasting model.

Prophet is a decomposable additive model (trend + seasonality + holidays) that works best on series with strong, regular seasonality and enough
history to estimate it (several full seasonal cycles). The adaptive selector in `model_selector.py` therefore excludes Prophet for
intermittent/lumpy demand or very short histories, where its seasonality assumptions do not hold.
"""

from __future__ import annotations

import pandas as pd
from prophet import Prophet

from core.models.base_model import BaseForecastModel


class ProphetModel(BaseForecastModel):
    name = "Prophet"

    def __init__(self, **prophet_params):
        default_params = dict(
            yearly_seasonality="auto",
            weekly_seasonality="auto",
            daily_seasonality=False,
            interval_width=0.9,
        )
        default_params.update(prophet_params)
        self._params = default_params
        self._model: Prophet | None = None
        self._freq: str = "D"

    def fit(self, train_series: pd.Series) -> "ProphetModel":
        df = pd.DataFrame({"ds": train_series.index, "y": train_series.values})
        self._model = Prophet(**self._params)
        self._model.fit(df)
        self._freq = pd.infer_freq(train_series.index) or "D"
        return self

    def predict(self, horizon: int) -> pd.Series:
        if self._model is None:
            raise RuntimeError("Model must be fit before predict().")
        future = self._model.make_future_dataframe(periods=horizon, freq=self._freq)
        forecast = self._model.predict(future)
        tail = forecast.tail(horizon)
        values = tail["yhat"].clip(lower=0).values
        return pd.Series(values, index=pd.DatetimeIndex(tail["ds"]), name="forecast")

    def supports_shap(self) -> bool:
        return False
