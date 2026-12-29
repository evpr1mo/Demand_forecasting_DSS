"""
Explainable AI (XAI) layer of the DSS, using SHAP.

"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def explain_model(model) -> tuple[shap.Explanation, pd.DataFrame] | None:
    """Compute SHAP values for a fitted tree-based model.

    Args:
        model: a fitted instance of LightGBMModel or CatBoostModel.

    Returns:
        A tuple (shap_explanation, feature_dataframe), or None if the
        model does not support SHAP explanations.
    """
    if not model.supports_shap():
        return None

    booster, X = model.get_shap_inputs()
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer(X)
    return shap_values, X


def top_feature_importance(shap_values: shap.Explanation, top_n: int = 10) -> pd.Series:
    """Rank features by mean absolute SHAP value (global importance),
    the standard way to summarize a SHAP explanation into one ranked
    table for the PDF report / GUI."""
    values = np.abs(shap_values.values).mean(axis=0)
    importance = pd.Series(values, index=shap_values.feature_names)
    return importance.sort_values(ascending=False).head(top_n)


def feature_importance_table(shap_values: shap.Explanation, top_n: int = 10) -> pd.DataFrame:
    """Return a richer importance table with both the magnitude and the
    *direction* of each feature's average effect.

    `mean_abs_shap` answers "how much does this feature matter overall"
    (the standard SHAP importance ranking). `mean_signed_shap` answers
    "does this feature tend to push the forecast up or down on average"
    — a positive value means higher-than-baseline values of the feature
    tend to increase the predicted demand, negative means the opposite.
    Note this is only an average direction; a single feature can still
    push predictions up in some periods and down in others.
    """
    abs_values = np.abs(shap_values.values).mean(axis=0)
    signed_values = shap_values.values.mean(axis=0)
    table = pd.DataFrame(
        {"mean_abs_shap": abs_values, "mean_signed_shap": signed_values},
        index=shap_values.feature_names,
    )
    return table.sort_values("mean_abs_shap", ascending=False).head(top_n)
