# Demand Forecasting DSS with Adaptive Model Selection

A decision support system (DSS) for demand forecasting. Instead of fixing one
model in advance, the system **measures the statistical profile of a demand
series first** (volatility, intermittency, seasonality, trend, history length)
and then **adaptively selects the most suitable forecasting model**, validating
the choice with rolling-origin cross-validation. Results come with SHAP
explanations, rule-based business recommendations, and exportable PDF/DOCX
reports. The interface is available in **Ukrainian and English**.

## Features

- **Series diagnostics**: coefficient of variation, ADI / CV² with the
  Syntetos–Boylan demand-pattern classification (smooth, erratic,
  intermittent, lumpy), and STL-based seasonality and trend strength.
- **Adaptive two-stage model selection** among LightGBM, CatBoost, Prophet and
  a Seasonal-Naive/Croston baseline (see [How it works](#how-it-works)).
- **Hyperparameter tuning** for the selected gradient-boosting model.
- **Explainability**: SHAP feature importance with the average direction of
  each feature's effect (tree-based models).
- **Decision-support recommendations**: demand trend, safety-stock guidance,
  forecast confidence, upcoming demand peak and seasonality planning, each
  derived from a computed statistic.
- **Data slicing**: optional filters (e.g. category, store, region) to forecast
  a concrete business slice rather than the aggregate total.
- **Reports**: PDF and editable DOCX, generated in the selected interface
  language, with an inline preview.
- **Model persistence**: download the trained model as a `.joblib` file.
- **Bilingual UI** (UK/EN) that keeps the uploaded data, filters and results
  when the language is switched.

## How it works

1. **Characterization** (`core/ts_features.py`). The series is profiled:
   ADI and CV² (thresholds 1.32 / 0.49) give the demand pattern; STL gives
   seasonality and trend strength; history length is expressed in seasonal
   cycles.
2. **Stage 1: rule-based narrowing** (`core/model_selector.py`). Models whose
   assumptions are violated are excluded:
   - Prophet is excluded for intermittent/lumpy demand or fewer than 2
     seasonal cycles of history;
   - LightGBM and CatBoost are excluded for series shorter than 40 periods;
   - the Seasonal-Naive/Croston baseline is always kept as a safety net.
3. **Stage 2: validation-based selection**. The remaining candidates are
   compared with rolling-origin cross-validation (up to 3 folds, falling back
   to a single holdout split on short series). The model with the lowest
   average **MASE** wins.
4. **Final model**. The winner is tuned (LightGBM/CatBoost), refitted on the
   full series, used to forecast, and explained (SHAP) before recommendations
   and the report are produced.

### Candidate models

| Model | Type | Notes |
|---|---|---|
| **LightGBM** | Gradient-boosted trees | Lag, rolling-window and calendar features; recursive multi-step forecast; SHAP |
| **CatBoost** | Gradient-boosted trees | Same features; ordered boosting, robust on small/noisy data; SHAP |
| **Prophet** | Additive decomposition (trend + seasonality) | Best for regular seasonality with enough history |
| **Seasonal-Naive / Croston** | Statistical baseline | Repeats the last seasonal cycle, or Croston's method when more than 30% of periods are zero |

## Quick start

**Requirements:** Python 3.10+ (developed on 3.11).

```bash
git clone <your-repository-url>
cd demand_forecasting_dss

python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

> **Prophet** needs a C++ toolchain (cmdstanpy backend). On Windows,
> `conda install -c conda-forge prophet` is usually the smoothest route if
> `pip install prophet` fails.

## Usage

1. **Data**: upload a CSV, choose the date and demand columns and the series
   frequency (daily / weekly / monthly), optionally filter by other columns,
   and build the series.
2. **Adaptive model selection**: set the forecast horizon and run the
   analysis. The series profile, the chosen model, tuned hyperparameters and
   the selection rationale are shown.
3. **Results**: forecast chart, candidate comparison (MAE, RMSE, MAPE, sMAPE,
   MASE), SHAP importance, and the trained-model download.
4. **Report & recommendations**: recommendations, then PDF/DOCX export.

Any CSV with a date column and a numeric demand column works. Three synthetic
datasets (smooth/seasonal, erratic, intermittent) are included in
`data/sample/` so you can see the selector make different decisions; they can
be regenerated with:

```bash
python data/sample/generate_sample_data.py
```

Public sales datasets that fit well: *Store Item Demand Forecasting
Challenge*, *Rossmann Store Sales*, *Walmart Recruiting – Store Sales
Forecasting*, *Corporación Favorita Grocery Sales Forecasting* (Kaggle). They
are not bundled with this repository.

## Project structure

```
demand_forecasting_dss/
├── app.py                          # Streamlit entry point (GUI)
├── requirements.txt
├── config/
│   └── settings.py                 # Constants, horizon defaults, UK/EN translations
├── core/
│   ├── data_loader.py              # CSV loading, validation, resampling
│   ├── ts_features.py              # Series characterization (ADI, CV², STL strengths)
│   ├── feature_engineering.py      # Lag / rolling / calendar features for tree models
│   ├── model_selector.py           # Two-stage adaptive selection, CV, tuning
│   ├── metrics.py                  # MAE, RMSE, MAPE, sMAPE, MASE
│   ├── explainer.py                # SHAP wrapper
│   ├── recommendation_engine.py    # Rule-based business recommendations
│   ├── report_generator.py         # PDF and DOCX reports
│   ├── model_persistence.py        # Save/load trained models (joblib)
│   └── models/
│       ├── base_model.py           # Abstract forecasting-model interface
│       ├── lightgbm_model.py
│       ├── catboost_model.py
│       ├── prophet_model.py
│       └── naive_model.py          # Seasonal-Naive / Croston baseline
├── gui/
│   └── charts.py                   # Plotly chart builders
├── data/
│   └── sample/                     # Synthetic demo datasets + generator
└── tests/
    └── test_core.py                # Sanity tests for the core logic
```

## Localization

All user-facing text lives in `config/settings.py` (`TRANSLATIONS`). Selection
rationale and recommendations are stored as structured data (template key +
parameters) and rendered in the chosen language on demand, so the same result
displays correctly in both languages without recomputation. To set the
author box in the sidebar, edit `AUTHOR_NAME` and `AUTHOR_INFO` in the same
file.

## Testing

```bash
python -m pytest tests/
```

The tests cover the core logic (pattern detection, metrics, input validation)
and do not require LightGBM, CatBoost or Prophet.

## Limitations

- The engineered features (lags 1–28, day-of-week/day-of-month) are designed
  for daily data; for weekly and monthly series the tree models still run, but
  their lag and calendar features are less meaningful.
- Croston's method produces a flat forecast and is used only inside the
  baseline model.
- Hyperparameter tuning evaluates a small predefined grid on a single holdout
  split.
- SHAP explanations are available only for LightGBM and CatBoost.

## Tech stack

Python · Streamlit · pandas · NumPy · scikit-learn · statsmodels · LightGBM ·
CatBoost · Prophet · SHAP · Plotly · Matplotlib · ReportLab · python-docx

## Author

Yevhenii Pryimak KA51mp, Master's thesis project, Igor Sikorsky Kyiv Polytechnic Institute
.
