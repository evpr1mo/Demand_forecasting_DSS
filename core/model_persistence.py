"""
Model artifact persistence.
"""

from __future__ import annotations

import joblib


def save_model(model, path: str) -> str:
    """Serialize a fitted forecasting model to `path` with joblib."""
    joblib.dump(model, path)
    return path


def load_model(path: str):
    """Load a previously saved forecasting model."""
    return joblib.load(path)
