"""
Adaptive model selection engine (the scientific core of the DSS).

Two-stage hybrid selection strategy:

  Stage 1 (rule-based candidate narrowing): uses the statistical characteristics of the series (`ts_features.TimeSeriesFeatures`) to
  exclude models whose assumptions are violated (e.g. Prophet is excluded when demand is intermittent/lumpy or history is too short
  to estimate seasonality reliably).

  Stage 2 (validation-based confirmation): the remaining candidates are evaluated with rolling-origin time-series cross-validation, and the
  candidate with the best average MASE is selected as the final model for the forecast horizon.

"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.settings import (
    MODEL_LIGHTGBM, MODEL_CATBOOST, MODEL_PROPHET, MODEL_NAIVE,
    PATTERN_INTERMITTENT, PATTERN_LUMPY,
)
from core.ts_features import TimeSeriesFeatures, extract_features
from core.metrics import evaluate_all
from core.models.lightgbm_model import LightGBMModel
from core.models.catboost_model import CatBoostModel
from core.models.prophet_model import ProphetModel
from core.models.naive_model import NaiveModel

# Minimum number of full seasonal cycles required before Prophet is
# considered a viable candidate (its seasonal component needs at least
# ~2 cycles to be estimated with any confidence).
MIN_CYCLES_FOR_PROPHET = 2

MODEL_FACTORY = {
    MODEL_LIGHTGBM: lambda: LightGBMModel(),
    MODEL_CATBOOST: lambda: CatBoostModel(),
    MODEL_PROPHET: lambda: ProphetModel(),
    MODEL_NAIVE: lambda: NaiveModel(),
}


@dataclass
class CandidateResult:
    """Cross-validation outcome for one candidate model."""
    model_name: str
    metrics: dict
    fold_mase: list = field(default_factory=list)


@dataclass
class SelectionResult:
    """Full outcome of the adaptive selection process, used by the GUI
    and PDF report to explain the DSS's decision to the user."""
    features: TimeSeriesFeatures
    excluded_models: dict          # model_name -> {"key":..., "params":...}
    candidate_results: list        # list[CandidateResult], sorted best-first
    chosen_model_name: str
    reasoning: list                # list[{"key": ..., "params": {...}}], see render_reasoning()


def render_reasoning(lang: str, reasoning: list) -> list[str]:
    """Render the structured `reasoning` list (list of {"key", "params"}
    dicts) into localized, filled-in bullet strings for language `lang`.

    Kept as a small standalone helper (rather than a method on
    SelectionResult) so both the GUI (app.py) and the report generator
    can call it identically, and so the selection result itself stays
    plain data that doesn't need to be recomputed just because the user
    switched the interface language.
    """
    from config.settings import T
    lines = []
    for item in reasoning:
        template = T(lang, item["key"])
        params = dict(item.get("params", {}))
        if "reason" in params and isinstance(params["reason"], dict):
            # Nested exclusion-reason template (see reason_excluded).
            params["reason"] = T(lang, params["reason"]["key"]).format(
                **params["reason"].get("params", {})
            )
        lines.append(template.format(**params))
    return lines


def _narrow_candidates(features: TimeSeriesFeatures) -> tuple[list[str], dict]:
    """Stage 1: rule-based exclusion of unsuitable models.

    Returns the list of remaining candidate model names and a dict
    mapping excluded model names to a *structured* exclusion reason
    ({"key": <translation template key>, "params": {...}}), so the GUI
    and report can render it in either interface language on demand
    instead of baking a single (English) sentence in at selection time.
    """
    candidates = list(MODEL_FACTORY.keys())
    excluded = {}

    is_intermittent_like = features.demand_pattern in (PATTERN_INTERMITTENT, PATTERN_LUMPY)
    too_short_for_prophet = features.n_seasonal_cycles < MIN_CYCLES_FOR_PROPHET

    if is_intermittent_like:
        candidates.remove(MODEL_PROPHET)
        excluded[MODEL_PROPHET] = {
            "key": "excl_reason_intermittent",
            "params": {"pattern": features.demand_pattern},
        }
    elif too_short_for_prophet:
        candidates.remove(MODEL_PROPHET)
        excluded[MODEL_PROPHET] = {
            "key": "excl_reason_short_for_prophet",
            "params": {"n_cycles": features.n_seasonal_cycles,
                       "min_cycles": MIN_CYCLES_FOR_PROPHET},
        }

    # Very short series cannot support the lag/rolling features the tree
    # models need (see feature_engineering.DEFAULT_LAGS, max lag = 28).
    if features.n_periods < 40:
        for m in (MODEL_LIGHTGBM, MODEL_CATBOOST):
            if m in candidates:
                candidates.remove(m)
                excluded[m] = {
                    "key": "excl_reason_short_for_trees",
                    "params": {"n_periods": features.n_periods},
                }

    if not candidates:
        # Safety net: always keep at least the naive baseline.
        candidates = [MODEL_NAIVE]

    return candidates, excluded


def _rolling_origin_cv(model_name: str, series: pd.Series, horizon: int,
                        n_folds: int, season: int) -> CandidateResult:
    """Stage 2: rolling-origin (walk-forward) time-series cross-validation for a single candidate model.

    Each fold trains on an expanding window and validates on the next `horizon` periods, which respects the temporal order of the data
    (no leakage from the future into training, unlike random k-fold CV).

    The minimum training size is *adaptive*: ideally we'd like at least two full seasonal cycles of history before trusting a fold, but on
    short series (~2 years of Weekly data with a 52-period season) demanding that much would leave zero usable folds. Instead the
    requirement is capped by what the series can actually provide, and if even the adaptive requirement yields no valid fold, a single
    plain holdout split (train on everything but the last `horizon` periods) is used as a fallback so the model is never scored as
    "infinitely bad" just because the series is on the shorter side.
    """
    fold_metrics = []
    usable_series = series.copy()
    n = len(usable_series)

    ideal_min_train = max(2 * season, 20)
    min_train_size = min(ideal_min_train, max(n - horizon, 10))

    # Compute fold cut points working backwards from the end of the series.
    max_possible_folds = max(1, (n - min_train_size) // horizon)
    folds = min(n_folds, max_possible_folds)
    folds = max(folds, 1)

    def _fit_predict_evaluate(train: pd.Series, test: pd.Series) -> dict | None:
        model = MODEL_FACTORY[model_name]()
        try:
            model.fit(train)
            preds = model.predict(horizon).values
        except Exception:
            return None
        return evaluate_all(test.values, preds, train.values, season=season)

    for fold in range(folds, 0, -1):
        cutoff = n - fold * horizon
        if cutoff < min_train_size:
            continue
        train = usable_series.iloc[:cutoff]
        test = usable_series.iloc[cutoff:cutoff + horizon]
        if len(test) < horizon:
            continue
        m = _fit_predict_evaluate(train, test)
        if m is not None:
            fold_metrics.append(m)

    if not fold_metrics and n > horizon + 5:
        # Fallback -> a single plain holdout split, ignoring the adaptive minimum-training-size requirement,
        # as long as there is enough data to fit the model at all. This guarantees a real (finite) score whenever a forecast is technically possible
        train = usable_series.iloc[:-horizon]
        test = usable_series.iloc[-horizon:]
        m = _fit_predict_evaluate(train, test)
        if m is not None:
            fold_metrics.append(m)

    if not fold_metrics:
        # Model failed even on the fallback holdout (e.g. series shorter
        # than the horizon) -> heavily penalize so it is not selected.
        return CandidateResult(model_name=model_name,
                                metrics={"MAE": np.inf, "RMSE": np.inf, "MAPE": np.inf,
                                         "sMAPE": np.inf, "MASE": np.inf},
                                fold_mase=[])

    avg_metrics = {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0]}
    return CandidateResult(
        model_name=model_name,
        metrics=avg_metrics,
        fold_mase=[f["MASE"] for f in fold_metrics],
    )


def select_model(series: pd.Series, horizon: int, n_folds: int = 3) -> SelectionResult:
    """Run the full two-stage adaptive selection process on `series`.

    Args:
        series: full historical demand series (train data available so far).
        horizon: forecast horizon to optimize model selection for.
        n_folds: number of rolling-origin CV folds to attempt.

    Returns:
        A SelectionResult describing the DSS's decision and the
        reasoning behind it, ready to be rendered by the GUI/report.
    """
    features = extract_features(series)
    candidates, excluded = _narrow_candidates(features)

    results = [
        _rolling_origin_cv(name, series, horizon, n_folds, features.seasonal_period)
        for name in candidates
    ]
    results.sort(key=lambda r: r.metrics["MASE"])
    chosen = results[0].model_name

    reasoning = [
        {"key": "reason_pattern",
         "params": {"pattern": features.demand_pattern, "adi": features.adi,
                    "cv2": features.cv2}},
        {"key": "reason_seasonality_trend",
         "params": {"seasonality": features.seasonality_strength,
                    "trend": features.trend_strength,
                    "period": features.seasonal_period}},
        {"key": "reason_history_length",
         "params": {"n_periods": features.n_periods,
                    "n_cycles": features.n_seasonal_cycles}},
    ]
    if excluded:
        for name, reason in excluded.items():
            reasoning.append({"key": "reason_excluded",
                               "params": {"model": name, "reason": reason}})
    reasoning.append({
        "key": "reason_selection_summary",
        "params": {"candidates": candidates, "n_folds": len(results[0].fold_mase),
                   "chosen": chosen, "mase": results[0].metrics["MASE"]},
    })

    return SelectionResult(
        features=features,
        excluded_models=excluded,
        candidate_results=results,
        chosen_model_name=chosen,
        reasoning=reasoning,
    )


# Small, short hyperparameter grids for the tree-based models

_LGBM_GRID = [
    dict(n_estimators=200, learning_rate=0.05, max_depth=4, num_leaves=15),
    dict(n_estimators=300, learning_rate=0.05, max_depth=6, num_leaves=31),
    dict(n_estimators=400, learning_rate=0.03, max_depth=8, num_leaves=63),
]
_CATBOOST_GRID = [
    dict(iterations=200, learning_rate=0.05, depth=4),
    dict(iterations=300, learning_rate=0.05, depth=6),
    dict(iterations=400, learning_rate=0.03, depth=8),
]

_TUNABLE_GRIDS = {
    MODEL_LIGHTGBM: _LGBM_GRID,
    MODEL_CATBOOST: _CATBOOST_GRID,
}


def tune_hyperparameters(model_name: str, series: pd.Series, horizon: int,
                          season: int) -> tuple[dict, float]:
    """Light hyperparameter search for the final chosen model.

    Returns:
        (best_params, best_mase) — best_params is `{}` for non-tunable
        models, meaning "use the class defaults".
    """
    grid = _TUNABLE_GRIDS.get(model_name)
    if not grid or len(series) <= horizon + 10:
        return {}, float("nan")

    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]

    model_class = type(MODEL_FACTORY[model_name]())
    best_params, best_mase = {}, float("inf")
    for params in grid:
        model = model_class(**params)
        try:
            model.fit(train)
            preds = model.predict(horizon).values
        except Exception:
            continue
        score = evaluate_all(test.values, preds, train.values, season=season)["MASE"]
        if score < best_mase:
            best_mase, best_params = score, params

    return best_params, best_mase


def fit_final_model(model_name: str, series: pd.Series, hyperparams: dict | None = None):
    """Fit the chosen model on the full available series (all data,
    not just the CV training folds), ready to forecast the true future.

    Args:
        model_name: name of the model chosen by `select_model`.
        series: the complete historical demand series.
        hyperparams: optional tuned hyperparameters (from
            `tune_hyperparameters`) to use instead of the class defaults.
    """
    if hyperparams:
        model = type(MODEL_FACTORY[model_name]())(**hyperparams)
    else:
        model = MODEL_FACTORY[model_name]()
    model.fit(series)
    return model
