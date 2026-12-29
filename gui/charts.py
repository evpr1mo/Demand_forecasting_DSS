"""
Reusable Plotly chart builders for the Streamlit GUI (`app.py`).
Kept separate from `app.py` so the layout code stays short and readable.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config.settings import T


def forecast_chart(history: pd.Series, forecast: pd.Series, title: str, lang: str = "uk") -> go.Figure:
    """Line chart of historical demand plus the forecasted horizon."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values,
                              mode="lines", name=T(lang, "chart_history"),
                              line=dict(color="#2c3e50")))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values,
                              mode="lines", name=T(lang, "chart_forecast"),
                              line=dict(color="#e67e22", dash="dash")))
    fig.update_layout(title=title, xaxis_title=T(lang, "chart_date_axis"),
                       yaxis_title=T(lang, "chart_demand_axis"),
                       template="plotly_white", height=420,
                       legend=dict(orientation="h", y=1.1))
    return fig


def comparison_chart(model_names: list[str], mase_values: list[float],
                      chosen_model: str, title: str, lang: str = "uk") -> go.Figure:
    """Bar chart comparing candidate models by MASE, highlighting the winner."""
    colors = ["#27ae60" if name == chosen_model else "#3498db" for name in model_names]
    fig = go.Figure(go.Bar(x=model_names, y=mase_values, marker_color=colors))
    fig.update_layout(title=title, yaxis_title=T(lang, "chart_mase_axis"),
                       template="plotly_white", height=380)
    return fig


def importance_chart(importance_df: pd.DataFrame, title: str, lang: str = "uk") -> go.Figure:
    """Horizontal bar chart of SHAP feature importances.

    Accepts the DataFrame produced by `explainer.feature_importance_table`
    (columns: mean_abs_shap, mean_signed_shap). Bars are colored by the
    average direction of each feature's effect: green means the
    feature tends, on average, to push the forecast up; red means it
    tends to push it down. Bar length still encodes the magnitude
    (mean_abs_shap), which is the standard SHAP importance ranking.
    """
    df = importance_df.sort_values("mean_abs_shap")
    bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in df["mean_signed_shap"]]
    fig = go.Figure(go.Bar(x=df["mean_abs_shap"], y=df.index, orientation="h",
                           marker_color=bar_colors))
    fig.update_layout(
        title=title,
        xaxis_title=T(lang, "chart_shap_axis"),
        template="plotly_white", height=420,
    )
    return fig


def demand_pattern_gauge(cv: float, adi: float, cv2: float) -> go.Figure:
    """Small indicator panel summarizing the intermittency metrics."""
    fig = go.Figure()
    fig.add_trace(go.Indicator(mode="number", value=round(cv, 3),
                                title={"text": "CV"}, domain={"row": 0, "column": 0}))
    fig.add_trace(go.Indicator(mode="number", value=round(adi, 3),
                                title={"text": "ADI"}, domain={"row": 0, "column": 1}))
    fig.add_trace(go.Indicator(mode="number", value=round(cv2, 3),
                                title={"text": "CV\u00b2"}, domain={"row": 0, "column": 2}))
    fig.update_layout(grid={"rows": 1, "columns": 3}, height=150,
                       margin=dict(t=30, b=0, l=0, r=0))
    return fig
