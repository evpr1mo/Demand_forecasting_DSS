"""
Forecast accuracy metrics used to compare candidate models during cross-validation and to display final results in the GUI/PDF report.
"""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Mean Absolute Percentage Error (%). Zero-demand periods are guarded with `eps` to avoid division by zero."""
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Symmetric MAPE (%), more robust than MAPE for low/zero demand."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom = np.where(denom < eps, eps, denom)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, season: int = 1) -> float:
    """Mean Absolute Scaled Error, scaled against a naive seasonal forecast computed on the training data. MASE < 1 means the model
    beats the naive baseline; this is the primary metric used by the adaptive model selector because it is comparable across series with
    very different scales (crucial when benchmarking across datasets)."""
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= season:
        scale = np.mean(np.abs(np.diff(y_train))) if len(y_train) > 1 else 1.0
    else:
        scale = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    scale = scale if scale > 1e-9 else 1e-9
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, season: int = 1) -> dict:
    """Compute the full metric set at once, returned as a dict for
    convenient display in tables and PDF reports."""
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, season=season),
    }
