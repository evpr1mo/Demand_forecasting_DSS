"""
Abstract interface every forecasting model in the DSS must implement.

Using a single common interface (fit/predict) is what makes the adaptive model selector able to treat LightGBM,
CatBoost, Prophet and the naive baseline interchangeably, cross-validate them the same way, and swap the
winner into the final forecast step without any special-casing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseForecastModel(ABC):
    """Common interface for all forecasting models used by the DSS."""

    #: human-readable model name, shown in the GUI and PDF report.
    name: str = "BaseModel"

    @abstractmethod
    def fit(self, train_series: pd.Series) -> "BaseForecastModel":
        """Fit the model on a training demand series (DatetimeIndex)."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, horizon: int) -> pd.Series:
        """Forecast `horizon` future periods, returned as a Series with a
        DatetimeIndex continuing directly after the training data."""
        raise NotImplementedError

    def supports_shap(self) -> bool:
        """Whether this model exposes feature importances explainable by
        SHAP's TreeExplainer. Only tree-based models do."""
        return False
