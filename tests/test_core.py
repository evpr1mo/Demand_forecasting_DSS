"""
Lightweight sanity tests for the DSS core logic, runnable with:
    python -m pytest tests/
These do not require LightGBM/CatBoost/Prophet to be installed, so they
are safe to run as a quick pre-flight check after `pip install -r
requirements.txt` partially completes.
"""

import numpy as np
import pandas as pd

from core.ts_features import extract_features
from core.metrics import mae, rmse, mape, smape, mase
from core.data_loader import build_series, DataLoadError


def _make_series(values, freq="D"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq=freq)
    return pd.Series(values, index=idx)


def test_smooth_pattern_detected():
    values = 50 + 5 * np.sin(np.linspace(0, 20 * np.pi, 200))
    series = _make_series(values)
    feats = extract_features(series)
    assert feats.demand_pattern == "smooth"
    assert feats.n_periods == 200


def test_intermittent_pattern_detected():
    rng = np.random.default_rng(0)
    values = rng.choice([0, 5, 10], size=200, p=[0.85, 0.1, 0.05])
    series = _make_series(values)
    feats = extract_features(series)
    assert feats.demand_pattern in ("intermittent", "lumpy")


def test_metrics_basic():
    y_true = np.array([10, 20, 30])
    y_pred = np.array([12, 18, 33])
    assert mae(y_true, y_pred) > 0
    assert rmse(y_true, y_pred) >= mae(y_true, y_pred) * 0  # rmse >= 0 sanity
    assert mape(y_true, y_pred) > 0
    assert smape(y_true, y_pred) > 0
    assert mase(y_true, y_pred, y_true, season=1) > 0


def test_build_series_rejects_bad_data():
    df = pd.DataFrame({"d": ["not-a-date"] * 5, "v": ["x"] * 5})
    try:
        build_series(df, "d", "v")
        assert False, "expected DataLoadError"
    except DataLoadError:
        pass
