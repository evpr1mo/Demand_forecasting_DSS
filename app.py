"""
Main entry point of the Demand Forecasting DSS graphical interface.

Run with:  streamlit run app.py

The interface is organized into four blocks:
upload data (with optional category filtering) -> adaptive model selection
-> results/visualizations -> report & decision-support recommendations.
A sidebar toggle switches all interface labels between Ukrainian (UK) and English (EN).
"""

from __future__ import annotations

import tempfile
import os

import streamlit as st
import pandas as pd

from config.settings import (
    T, DEFAULT_HORIZON, DEFAULT_CV_FOLDS, HORIZON_DEFAULTS,
    AUTHOR_NAME, AUTHOR_INFO,
)
from core.data_loader import load_csv, build_series, DataLoadError
from core.model_selector import select_model, fit_final_model, tune_hyperparameters, render_reasoning
from core.explainer import explain_model, feature_importance_table
from core.report_generator import generate_pdf_report, generate_docx_report
from core.model_persistence import save_model
from core.recommendation_engine import generate_recommendations, render_recommendation
from gui.charts import forecast_chart, comparison_chart, importance_chart

st.set_page_config(page_title="Demand Forecasting DSS", layout="wide")

# --- Session state initialization --------------------------------------
for key, default in {
    "lang": "uk",
    "series": None,
    "dataset_name": None,
    "freq": "D",
    "series_context": {},
    "selection": None,
    "final_model": None,
    "forecast": None,
    "importance": None,
    "horizon": DEFAULT_HORIZON,
    "tuned_params": None,
    "recommendations": None,
    "pdf_bytes": None,
    "docx_bytes": None,
    "active_tab": "data",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --- Sidebar: language switch + author box -------------------------------

def _on_language_change():
    st.session_state["lang"] = st.session_state["lang_radio"]


with st.sidebar:
    st.radio(
        T(st.session_state["lang"], "sidebar_language"),
        options=["uk", "en"],
        format_func=lambda x: "Українська" if x == "uk" else "English",
        index=0 if st.session_state["lang"] == "uk" else 1,
        key="lang_radio",
        on_change=_on_language_change,
    )

lang = st.session_state["lang"]

with st.sidebar:
    st.markdown("---")
    st.caption(f"**{T(lang, 'author_label')}:** {AUTHOR_NAME[lang]}")
    st.caption(AUTHOR_INFO[lang])

st.title(T(lang, "app_title"))

# --- "Tabs" ---------------------------------------------------------------

_TAB_LABEL_KEYS = {
    "data": "tab_data",
    "analysis": "tab_analysis",
    "results": "tab_results",
    "report": "tab_report_new",
}
active_tab = st.radio(
    "navigation",
    options=["data", "analysis", "results", "report"],
    format_func=lambda x: T(lang, _TAB_LABEL_KEYS[x]),
    key="active_tab",
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()

# =========================================================================
# TAB 1 — DATA (with optional categorical filtering)
# =========================================================================
if active_tab == "data":
    uploaded = st.file_uploader(T(lang, "upload_prompt"), type=["csv"], key="file_uploader")
    if uploaded is not None:
        try:
            raw_df = load_csv(uploaded)
            st.dataframe(raw_df.head(10), use_container_width=True)

            cols = list(raw_df.columns)
            col1, col2, col3 = st.columns(3)
            with col1:
                date_col = st.selectbox(T(lang, "date_col"), cols, index=0, key="date_col_select")
            with col2:
                value_col = st.selectbox(T(lang, "value_col"), cols,
                                          index=min(1, len(cols) - 1), key="value_col_select")
            with col3:
                freq = st.selectbox(
                    T(lang, "freq_label"),
                    options=["D", "W", "M"],
                    format_func=lambda f: {"D": T(lang, "freq_daily"), "W": T(lang, "freq_weekly"),
                                            "M": T(lang, "freq_monthly")}[f],
                    key="freq_select",
                )

            # Optional slice filters: let the user narrow the raw dataset down to one specific combination
            #  (e.g. Category=Groceries, Store ID=S013) before the demand series is built
            candidate_filter_cols = [
                c for c in cols
                if c not in (date_col, value_col)
                and (raw_df[c].dtype == object or raw_df[c].nunique() <= 50)
            ]
            filter_cols = st.multiselect(T(lang, "filter_cols_label"), candidate_filter_cols,
                                          key="filter_cols_multiselect")
            filters = {}
            if filter_cols:
                filter_ui_cols = st.columns(len(filter_cols))
                for i, fc in enumerate(filter_cols):
                    with filter_ui_cols[i]:
                        options = sorted(raw_df[fc].dropna().unique().tolist())
                        filters[fc] = st.selectbox(fc, options, key=f"filter_{fc}")
                st.caption(f"{T(lang, 'filter_context_caption')} "
                           f"{', '.join(f'{k} = {v}' for k, v in filters.items())}")

            if st.button(T(lang, "build_series_button"), key="build_series_btn"):
                filtered_df = raw_df
                for col, val in filters.items():
                    filtered_df = filtered_df[filtered_df[col] == val]

                if filtered_df.empty:
                    st.error(T(lang, "empty_filter_error"))
                else:
                    series = build_series(filtered_df, date_col, value_col, freq=freq)
                    st.session_state["series"] = series
                    st.session_state["dataset_name"] = uploaded.name
                    st.session_state["freq"] = freq
                    st.session_state["series_context"] = filters
                    st.success(T(lang, "series_loaded_success").format(
                        col=T(lang, "value_col"), n=len(series),
                        start=series.index.min().date(), end=series.index.max().date(),
                    ))
        except DataLoadError as e:
            st.error(str(e))

    if st.session_state["series"] is not None:
        st.line_chart(st.session_state["series"])

# =========================================================================
# TAB 2 — ADAPTIVE MODEL SELECTION
# =========================================================================
if active_tab == "analysis":
    if st.session_state["series"] is None:
        st.warning(T(lang, "no_data_warning"))
    else:
        series = st.session_state["series"]
        freq = st.session_state.get("freq", "D")

        # Horizon slider bounds/default adapt to the series frequency (see config.settings.HORIZON_DEFAULTS) and are further capped
        # by the available history, so the UI doesn't invite horizons that are unreasonably long relative to the data at hand.
        defaults = HORIZON_DEFAULTS.get(freq, HORIZON_DEFAULTS["D"])
        max_horizon = max(defaults["min"], min(defaults["max"], len(series) // 3))
        min_horizon = min(defaults["min"], max_horizon)
        default_horizon = min(defaults["default"], max_horizon)
        default_horizon = max(default_horizon, min_horizon)

        horizon = st.slider(T(lang, "horizon_label"), min_value=min_horizon,
                             max_value=max_horizon, value=default_horizon, step=1,
                             key="horizon_slider")
        st.session_state["horizon"] = horizon

        if st.button(T(lang, "run_analysis"), type="primary", key="run_analysis_btn"):
            with st.spinner("..."):
                selection = select_model(series, horizon=horizon, n_folds=DEFAULT_CV_FOLDS)

                # Light hyperparameter tuning for the final chosen model (only meaningful for LightGBM/CatBoost;
                # returns {} for Prophet/naive (uses class defaults)).
                tuned_params, _ = tune_hyperparameters(
                    selection.chosen_model_name, series, horizon=horizon,
                    season=selection.features.seasonal_period,
                )
                final_model = fit_final_model(selection.chosen_model_name, series,
                                               hyperparams=tuned_params)
                forecast = final_model.predict(horizon)

                importance = None
                explanation = explain_model(final_model)
                if explanation is not None:
                    shap_values, _ = explanation
                    importance = feature_importance_table(shap_values)

                recommendations = generate_recommendations(
                    selection.features, selection, series, forecast,
                )

                st.session_state["selection"] = selection
                st.session_state["final_model"] = final_model
                st.session_state["forecast"] = forecast
                st.session_state["importance"] = importance
                st.session_state["tuned_params"] = tuned_params
                st.session_state["recommendations"] = recommendations
                # Reset any previously generated report bytes, since they would otherwise silently describe the previous run.
                st.session_state["pdf_bytes"] = None
                st.session_state["docx_bytes"] = None

        if st.session_state["selection"] is not None:
            selection = st.session_state["selection"]
            f = selection.features

            # Warn when the chosen candidate's score came from a single holdout split rather than proper multi-fold CV (short series).
            best_result = min(selection.candidate_results, key=lambda r: r.metrics["MASE"])
            if len(best_result.fold_mase) <= 1:
                st.warning(T(lang, "cv_warning"))

            st.subheader(T(lang, "features_header"))
            feat_cols = st.columns(4)
            feat_cols[0].metric(T(lang, "pattern_label"), f.demand_pattern)
            feat_cols[1].metric("CV", f"{f.cv:.2f}")
            feat_cols[2].metric(T(lang, "seasonality_label"), f"{f.seasonality_strength:.2f}")
            feat_cols[3].metric(T(lang, "trend_label"), f"{f.trend_strength:.2f}")

            st.subheader(T(lang, "chosen_model_header"))
            st.success(f"**{selection.chosen_model_name}**")

            tuned_params = st.session_state.get("tuned_params")
            if tuned_params:
                st.caption(f"{T(lang, 'tuned_params_header')}: {tuned_params}")

            st.subheader(T(lang, "reasoning_header"))
            for line in render_reasoning(lang, selection.reasoning):
                st.markdown(f"- {line}")

# =========================================================================
# TAB 3 — RESULTS
# =========================================================================
if active_tab == "results":
    if st.session_state["selection"] is None:
        st.warning(T(lang, "no_analysis_warning"))
    else:
        selection = st.session_state["selection"]
        series = st.session_state["series"]
        forecast = st.session_state["forecast"]
        importance = st.session_state["importance"]

        st.subheader(T(lang, "forecast_header"))
        st.plotly_chart(
            forecast_chart(series, forecast, T(lang, "forecast_header"), lang),
            use_container_width=True, key="results_forecast_chart",
        )

        st.subheader(T(lang, "comparison_header"))
        names = [r.model_name for r in selection.candidate_results]
        mase_vals = [r.metrics["MASE"] for r in selection.candidate_results]
        st.plotly_chart(
            comparison_chart(names, mase_vals, selection.chosen_model_name,
                              T(lang, "comparison_header"), lang),
            use_container_width=True, key="results_comparison_chart",
        )
        comp_df = pd.DataFrame([r.metrics for r in selection.candidate_results],
                                index=names)
        st.dataframe(comp_df, use_container_width=True)

        if importance is not None:
            st.subheader(T(lang, "shap_header"))
            st.plotly_chart(
                importance_chart(importance, T(lang, "shap_header"), lang),
                use_container_width=True, key="results_importance_chart",
            )
            st.caption(T(lang, "shap_table_header"))
            st.dataframe(importance, use_container_width=True)

        st.divider()
        final_model = st.session_state["final_model"]
        if final_model is not None:
            tmp_model_path = os.path.join(tempfile.gettempdir(), "dss_model.joblib")
            save_model(final_model, tmp_model_path)
            with open(tmp_model_path, "rb") as f:
                st.download_button(
                    T(lang, "download_model"), data=f.read(),
                    file_name=f"dss_{selection.chosen_model_name.lower()}_model.joblib",
                    mime="application/octet-stream",
                    key="download_model_btn",
                )

# =========================================================================
# TAB 4 — REPORT & RECOMMENDATIONS (PDF + DOCX, with an inline preview)
# =========================================================================
if active_tab == "report":
    if st.session_state["selection"] is None:
        st.warning(T(lang, "no_analysis_warning"))
    else:
        selection = st.session_state["selection"]
        series = st.session_state["series"]
        forecast = st.session_state["forecast"]
        importance = st.session_state["importance"]
        recommendations = st.session_state["recommendations"]
        context = st.session_state.get("series_context") or {}

        # --- Recommendations are always shown here (computed already in the analysis step),
        #  independent of whether a report file has been generated yet
        st.subheader(T(lang, "recommendations_header"))
        if context:
            st.caption(f"{T(lang, 'filter_context_caption')} "
                       f"{', '.join(f'{k} = {v}' for k, v in context.items())}")
        if recommendations:
            level_to_fn = {"success": st.success, "warning": st.warning, "info": st.info}
            for rec in recommendations:
                title, detail = render_recommendation(lang, rec)
                level_to_fn.get(rec.level, st.info)(f"**{title}**\n\n{detail}")
        else:
            st.info(T(lang, "no_recommendations"))

        st.divider()

        if st.button(T(lang, "generate_report"), type="primary", key="generate_report_btn"):
            with st.spinner("..."):
                dataset_name = st.session_state["dataset_name"] or "uploaded_dataset.csv"

                pdf_path = os.path.join(tempfile.gettempdir(), "dss_report.pdf")
                docx_path = os.path.join(tempfile.gettempdir(), "dss_report.docx")
                generate_pdf_report(pdf_path, dataset_name, selection, series, forecast,
                                     importance, recommendations, context, lang=lang)
                generate_docx_report(docx_path, dataset_name, selection, series, forecast,
                                      importance, recommendations, context, lang=lang)

                with open(pdf_path, "rb") as f:
                    st.session_state["pdf_bytes"] = f.read()
                with open(docx_path, "rb") as f:
                    st.session_state["docx_bytes"] = f.read()

        if st.session_state.get("pdf_bytes"):
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    T(lang, "download_pdf"), data=st.session_state["pdf_bytes"],
                    file_name="demand_forecast_dss_report.pdf", mime="application/pdf",
                    key="download_pdf_btn",
                )
            with dl_col2:
                st.download_button(
                    T(lang, "download_docx"), data=st.session_state["docx_bytes"],
                    file_name="demand_forecast_dss_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key="download_docx_btn",
                )

            # --- Inline preview: render the same content the PDF/DOCX contain, directly in the tab.
            st.divider()
            st.subheader(T(lang, "report_preview_header"))

            f = selection.features
            st.markdown(f"**{T(lang, 'features_header')}**")
            feat_df = pd.DataFrame([{
                "n_periods": f.n_periods, "n_zero_periods": f.n_zero_periods,
                "mean_demand": round(f.mean_demand, 2), "CV": round(f.cv, 3),
                "ADI": round(f.adi, 3), "CV2": round(f.cv2, 3),
                "pattern": f.demand_pattern,
                "seasonality_strength": round(f.seasonality_strength, 3),
                "trend_strength": round(f.trend_strength, 3),
                "seasonal_period": f.seasonal_period,
            }])
            st.dataframe(feat_df, use_container_width=True)

            st.markdown(f"**{T(lang, 'reasoning_header')}**")
            for line in render_reasoning(lang, selection.reasoning):
                st.markdown(f"- {line}")
            st.success(f"{T(lang, 'chosen_model_header')}: **{selection.chosen_model_name}**")

            st.markdown(f"**{T(lang, 'comparison_header')}**")
            names = [r.model_name for r in selection.candidate_results]
            comp_df = pd.DataFrame([r.metrics for r in selection.candidate_results], index=names)
            st.dataframe(comp_df, use_container_width=True)
            st.plotly_chart(
                comparison_chart(names, [r.metrics["MASE"] for r in selection.candidate_results],
                                  selection.chosen_model_name, T(lang, "comparison_header"), lang),
                use_container_width=True, key="report_comparison_chart",
            )

            st.markdown(f"**{T(lang, 'forecast_header')}**")
            st.plotly_chart(forecast_chart(series, forecast, T(lang, "forecast_header"), lang),
                             use_container_width=True, key="report_forecast_chart")

            if importance is not None:
                st.markdown(f"**{T(lang, 'shap_header')}**")
                st.plotly_chart(importance_chart(importance, T(lang, "shap_header"), lang),
                                 use_container_width=True, key="report_importance_chart")
                st.dataframe(importance, use_container_width=True)
