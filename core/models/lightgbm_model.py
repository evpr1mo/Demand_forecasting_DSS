"""
LightGBM-based forecasting model.

Demand forecasting is framed as a supervised-learning regression problem using lag/rolling/calendar features (see `feature_engineering.py`).
Multi-step-ahead forecasting is performed recursively: each predicted value is fed back in as a lag feature for the next step
(standard approach for tree-based models on time series).
"""

from __future__ import annotations

import pandas as pd
import lightgbm as lgb

from core.models.base_model import BaseForecastModel
from core.feature_engineering import build_feature_table, feature_columns, DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS


class LightGBMModel(BaseForecastModel):
    name = "LightGBM"

    def __init__(self, **lgb_params):
        default_params = dict(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            min_child_samples=5,
            random_state=42,
            verbosity=-1,
        )
        default_params.update(lgb_params)
        self._params = default_params
        self._model: lgb.LGBMRegressor | None = None
        self._history: pd.Series | None = None

    def fit(self, train_series: pd.Series) -> "LightGBMModel":
        table = build_feature_table(train_series)
        features = feature_columns(table)
        self._model = lgb.LGBMRegressor(**self._params)
        self._model.fit(table[features], table["target"])
        self._history = train_series.copy()
        self._feature_names = features
        return self

    def predict(self, horizon: int) -> pd.Series:
        if self._model is None or self._history is None:
            raise RuntimeError("Model must be fit before predict().")

        history = self._history.copy()
        freq = pd.infer_freq(history.index) or "D"
        future_index = pd.date_range(
            history.index[-1], periods=horizon + 1, freq=freq
        )[1:]

        predictions = []
        for date in future_index:
            extended = pd.concat([history, pd.Series([0.0], index=[date])])
            table = build_feature_table(extended)
            row = table.loc[[date], self._feature_names]
            pred = float(self._model.predict(row)[0])
            pred = max(pred, 0.0)  # demand cannot be negative
            predictions.append(pred)
            history.loc[date] = pred  # feed back for recursive forecasting

        return pd.Series(predictions, index=future_index, name="forecast")

    def supports_shap(self) -> bool:
        return True

    def get_shap_inputs(self):
        """Return (fitted_booster, X) needed by shap.TreeExplainer."""
        table = build_feature_table(self._history)
        return self._model, table[self._feature_names]
