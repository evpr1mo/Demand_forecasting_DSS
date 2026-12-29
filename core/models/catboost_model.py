"""
CatBoost-based forecasting model.

Same recursive multi-step approach as the LightGBM model, but using CatBoost's regressor,
which tends to handle noisy/erratic demand series particularly well thanks to its ordered boosting scheme (less prone to
overfitting on small/noisy datasets than plain GBDT).
"""

from __future__ import annotations

import pandas as pd
from catboost import CatBoostRegressor

from core.models.base_model import BaseForecastModel
from core.feature_engineering import build_feature_table, feature_columns


class CatBoostModel(BaseForecastModel):
    name = "CatBoost"

    def __init__(self, **cb_params):
        default_params = dict(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
        )
        default_params.update(cb_params)
        self._params = default_params
        self._model: CatBoostRegressor | None = None
        self._history: pd.Series | None = None

    def fit(self, train_series: pd.Series) -> "CatBoostModel":
        table = build_feature_table(train_series)
        features = feature_columns(table)
        self._model = CatBoostRegressor(**self._params)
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
            pred = max(pred, 0.0)
            predictions.append(pred)
            history.loc[date] = pred

        return pd.Series(predictions, index=future_index, name="forecast")

    def supports_shap(self) -> bool:
        return True

    def get_shap_inputs(self):
        """Return (fitted_model, X) needed by shap.TreeExplainer."""
        table = build_feature_table(self._history)
        return self._model, table[self._feature_names]
