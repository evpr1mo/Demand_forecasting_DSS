"""
Recommendation engine — the "decision support" component of the DSS.

Turns the numeric outputs already computed elsewhere (forecast, time-series characteristics, model comparison) into a short list of concrete,
data-driven recommendations for an inventory/purchasing decision-maker. Every message below is generated from an actually-computed number and
threshold.

Recommendations are stored as *structured* data (a template key plus the numeric/text parameters that fill it in)
func `render_recommendation()` at the bottom of this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config.settings import PATTERN_ERRATIC, PATTERN_LUMPY, PATTERN_INTERMITTENT, T
from core.ts_features import TimeSeriesFeatures
from core.model_selector import SelectionResult

# Thresholds used by the rules below, named so they can be tuned/cited
# explicitly in the thesis methodology section.
TREND_CHANGE_THRESHOLD_PCT = 10.0     # % change vs. recent history to flag a trend
HIGH_VARIABILITY_CV_THRESHOLD = 0.30  # forecast CV above this -> "volatile"
PEAK_RATIO_THRESHOLD = 1.15           # forecast peak vs. mean ratio to flag a peak
MASE_HIGH_CONFIDENCE = 0.75
MASE_MEDIUM_CONFIDENCE = 1.20
SEASONALITY_STRENGTH_THRESHOLD = 0.50


@dataclass
class Recommendation:
    """One recommendation item, ready for GUI/report rendering.

    `title_key`/`detail_key` are translation-template keys (see
    config.settings.TRANSLATIONS) and `params` holds the values used to
    fill them in; use `render_recommendation(lang, rec)` to get the
    actual localized (title, detail) strings.
    """
    title_key: str
    detail_key: str
    params: dict = field(default_factory=dict)
    level: str = "info"  # "info" | "success" | "warning"


def _trend_recommendation(history: pd.Series, forecast: pd.Series) -> Recommendation:
    horizon = len(forecast)
    recent = history.iloc[-horizon:] if len(history) >= horizon else history
    recent_mean = float(recent.mean())
    forecast_mean = float(forecast.mean())
    pct_change = 0.0 if recent_mean <= 1e-9 else (forecast_mean - recent_mean) / recent_mean * 100

    if pct_change >= TREND_CHANGE_THRESHOLD_PCT:
        return Recommendation(
            title_key="rec_title_growth", detail_key="rec_detail_growth",
            params={"horizon": horizon, "pct_change": pct_change,
                    "forecast_mean": forecast_mean, "recent_mean": recent_mean},
            level="warning",
        )
    if pct_change <= -TREND_CHANGE_THRESHOLD_PCT:
        return Recommendation(
            title_key="rec_title_decline", detail_key="rec_detail_decline",
            params={"horizon": horizon, "pct_change_abs": abs(pct_change),
                    "forecast_mean": forecast_mean, "recent_mean": recent_mean},
            level="warning",
        )
    return Recommendation(
        title_key="rec_title_stable", detail_key="rec_detail_stable",
        params={"forecast_mean": forecast_mean, "recent_mean": recent_mean,
                "threshold": TREND_CHANGE_THRESHOLD_PCT},
        level="success",
    )


def _safety_stock_recommendation(features: TimeSeriesFeatures, forecast: pd.Series) -> Recommendation:
    forecast_mean = float(forecast.mean())
    forecast_cv = float(forecast.std(ddof=0) / forecast_mean) if forecast_mean > 0 else 0.0
    high_variability = (
        features.demand_pattern in (PATTERN_ERRATIC, PATTERN_LUMPY, PATTERN_INTERMITTENT)
        or forecast_cv > HIGH_VARIABILITY_CV_THRESHOLD
    )

    if high_variability:
        return Recommendation(
            title_key="rec_title_uncertainty", detail_key="rec_detail_uncertainty",
            params={"pattern": features.demand_pattern, "forecast_cv": forecast_cv},
            level="warning",
        )
    return Recommendation(
        title_key="rec_title_stable_dynamics", detail_key="rec_detail_stable_dynamics",
        params={"forecast_cv": forecast_cv},
        level="success",
    )


def _peak_recommendation(forecast: pd.Series):
    if forecast.empty:
        return None
    peak_date = forecast.idxmax()
    peak_value = float(forecast.max())
    avg = float(forecast.mean())
    if avg <= 1e-9 or peak_value <= avg * PEAK_RATIO_THRESHOLD:
        return None
    return Recommendation(
        title_key="rec_title_peak", detail_key="rec_detail_peak",
        params={"peak_value": peak_value, "peak_date": peak_date.date(),
                "peak_pct": (peak_value / avg - 1) * 100},
        level="info",
    )


def _confidence_recommendation(selection: SelectionResult) -> Recommendation:
    mase = min(r.metrics["MASE"] for r in selection.candidate_results)
    if mase < MASE_HIGH_CONFIDENCE:
        level_key, advice_key, ui_level = "confidence_level_high", "confidence_advice_high", "success"
    elif mase < MASE_MEDIUM_CONFIDENCE:
        level_key, advice_key, ui_level = "confidence_level_medium", "confidence_advice_medium", "info"
    else:
        level_key, advice_key, ui_level = "confidence_level_low", "confidence_advice_low", "warning"
    return Recommendation(
        title_key="rec_title_confidence", detail_key="rec_detail_confidence",
        params={"level_key": level_key, "advice_key": advice_key,
                "model": selection.chosen_model_name, "mase": mase},
        level=ui_level,
    )


def _seasonality_recommendation(features: TimeSeriesFeatures):
    if features.seasonality_strength <= SEASONALITY_STRENGTH_THRESHOLD:
        return None
    return Recommendation(
        title_key="rec_title_seasonality", detail_key="rec_detail_seasonality",
        params={"seasonality": features.seasonality_strength,
                "period": features.seasonal_period},
        level="info",
    )


def generate_recommendations(features: TimeSeriesFeatures, selection: SelectionResult,
                              history: pd.Series, forecast: pd.Series) -> list[Recommendation]:
    """Compute the full set of decision-support recommendations for one
    completed forecast run."""
    recs = [
        _trend_recommendation(history, forecast),
        _safety_stock_recommendation(features, forecast),
        _confidence_recommendation(selection),
    ]
    peak = _peak_recommendation(forecast)
    if peak is not None:
        recs.append(peak)
    seasonal = _seasonality_recommendation(features)
    if seasonal is not None:
        recs.append(seasonal)
    return recs


def render_recommendation(lang: str, rec: Recommendation) -> tuple[str, str]:
    """Render one Recommendation's (title, detail) into language `lang`.

    Handles the one recommendation (forecast confidence) whose detail
    text itself embeds two further translatable sub-strings (the
    confidence level word and the advice sentence) via `*_key` params.
    """
    params = dict(rec.params)
    if "level_key" in params:
        params["level"] = T(lang, params.pop("level_key"))
    if "advice_key" in params:
        params["advice"] = T(lang, params.pop("advice_key"))
    title = T(lang, rec.title_key).format(**params)
    detail = T(lang, rec.detail_key).format(**params)
    return title, detail
