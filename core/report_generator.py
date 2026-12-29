"""
PDF/DOCX report generator.

Assembles the DSS's full analysis into a single downloadable document:
time-series characteristics, adaptive selection reasoning, model
comparison, the final forecast, decision-support recommendations, and
SHAP feature explanations (with direction, not just magnitude).

Both `generate_pdf_report` and `generate_docx_report` take a `lang`
argument ('uk' or 'en') and render every section — headers, table
columns, the selection-rationale bullets, and the recommendations —
in that language, via `config.settings.T` and the structured
reasoning/recommendation renderers.
"""

from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, required for server-side rendering
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
)
from docx import Document
from docx.shared import Cm

from config.settings import T
from core.model_selector import SelectionResult, render_reasoning
from core.recommendation_engine import Recommendation, render_recommendation


def _fig_buffer(fig) -> io.BytesIO:
    """Render a matplotlib figure into an in-memory PNG buffer and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _fig_to_rl_image(fig, width_cm: float = 16) -> RLImage:
    """Render a matplotlib figure into a reportlab Image flowable."""
    buf = _fig_buffer(fig)
    return RLImage(buf, width=width_cm * cm, height=width_cm * 0.55 * cm)


def _forecast_chart_fig(history: pd.Series, forecast: pd.Series, lang: str):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(history.index, history.values, label=T(lang, "chart_history"), color="#2c3e50")
    ax.plot(forecast.index, forecast.values, label=T(lang, "chart_forecast"),
            color="#e67e22", linestyle="--")
    ax.set_title(T(lang, "chart_forecast_title"))
    ax.set_xlabel(T(lang, "chart_date_axis"))
    ax.set_ylabel(T(lang, "chart_demand_axis"))
    ax.legend()
    fig.autofmt_xdate()
    return fig


def _comparison_chart_fig(selection: SelectionResult, lang: str):
    names = [r.model_name for r in selection.candidate_results]
    values = [r.metrics["MASE"] for r in selection.candidate_results]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(names, values, color="#3498db")
    winner_idx = names.index(selection.chosen_model_name)
    bars[winner_idx].set_color("#27ae60")
    ax.set_ylabel(T(lang, "chart_mase_axis"))
    ax.set_title(T(lang, "chart_comparison_title"))
    return fig


def _importance_chart_fig(importance_df: pd.DataFrame, lang: str):
    df = importance_df.sort_values("mean_abs_shap")
    bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in df["mean_signed_shap"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(df.index, df["mean_abs_shap"], color=bar_colors)
    ax.set_xlabel(T(lang, "chart_shap_axis"))
    ax.set_title(T(lang, "chart_importance_title"))
    return fig


def _forecast_chart(history: pd.Series, forecast: pd.Series, lang: str) -> RLImage:
    return _fig_to_rl_image(_forecast_chart_fig(history, forecast, lang))


def _comparison_chart(selection: SelectionResult, lang: str) -> RLImage:
    return _fig_to_rl_image(_comparison_chart_fig(selection, lang))


def _importance_chart(importance_df: pd.DataFrame, lang: str) -> RLImage:
    return _fig_to_rl_image(_importance_chart_fig(importance_df, lang))


def _context_line(context: dict | None) -> str | None:
    """Human-readable summary of which data slice was forecasted, e.g.
    'Category = Groceries, Store ID = S013'. Returns None if no filters
    were applied (the series covers the whole uploaded dataset)."""
    if not context:
        return None
    return ", ".join(f"{k} = {v}" for k, v in context.items())


def _feature_rows(lang: str, f) -> list[tuple[str, str]]:
    return [
        (T(lang, "report_metric_periods"), f"{f.n_periods}"),
        (T(lang, "report_metric_zero_periods"), f"{f.n_zero_periods}"),
        (T(lang, "report_metric_mean_demand"), f"{f.mean_demand:.2f}"),
        (T(lang, "report_metric_cv"), f"{f.cv:.3f}"),
        (T(lang, "report_metric_adi"), f"{f.adi:.3f}"),
        (T(lang, "report_metric_cv2"), f"{f.cv2:.3f}"),
        (T(lang, "report_metric_pattern"), f.demand_pattern),
        (T(lang, "report_metric_seasonality"), f"{f.seasonality_strength:.3f}"),
        (T(lang, "report_metric_trend"), f"{f.trend_strength:.3f}"),
        (T(lang, "report_metric_seasonal_period"), f"{f.seasonal_period}"),
    ]


def generate_pdf_report(output_path: str, dataset_name: str,
                         selection: SelectionResult,
                         history: pd.Series, forecast: pd.Series,
                         importance: pd.DataFrame | None = None,
                         recommendations: list[Recommendation] | None = None,
                         context: dict | None = None,
                         lang: str = "uk") -> str:
    """Build the full PDF report and write it to `output_path`."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], fontSize=18)
    h2 = styles["Heading2"]
    body = styles["BodyText"]

    doc = SimpleDocTemplate(output_path, pagesize=A4,
                             topMargin=2 * cm, bottomMargin=2 * cm)
    story = []

    story.append(Paragraph(T(lang, "report_title"), title_style))
    story.append(Paragraph(f"{T(lang, 'report_dataset_label')}: {dataset_name}", body))
    ctx_line = _context_line(context)
    if ctx_line:
        story.append(Paragraph(f"{T(lang, 'report_slice_label')}: {ctx_line}", body))
    story.append(Spacer(1, 0.5 * cm))

    # --- Time-series characteristics -----------------------------------
    story.append(Paragraph(T(lang, "report_section_1"), h2))
    f = selection.features
    feature_rows = [[T(lang, "report_metric_col"), T(lang, "report_value_col")]] + \
        [list(row) for row in _feature_rows(lang, f)]
    table = Table(feature_rows, colWidths=[9 * cm, 6 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.5 * cm))

    # --- Adaptive selection reasoning -----------------------------------
    story.append(Paragraph(T(lang, "report_section_2"), h2))
    for line in render_reasoning(lang, selection.reasoning):
        story.append(Paragraph(f"• {line}", body))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        f"<b>{T(lang, 'report_selected_model').format(model=selection.chosen_model_name)}</b>",
        body))
    story.append(Spacer(1, 0.5 * cm))

    # --- Model comparison -------------------------------------------------
    story.append(Paragraph(T(lang, "report_section_3"), h2))
    comp_rows = [["Model", "MAE", "RMSE", "MAPE %", "sMAPE %", "MASE"]]
    for r in selection.candidate_results:
        comp_rows.append([
            r.model_name,
            f"{r.metrics['MAE']:.2f}", f"{r.metrics['RMSE']:.2f}",
            f"{r.metrics['MAPE']:.2f}", f"{r.metrics['sMAPE']:.2f}",
            f"{r.metrics['MASE']:.3f}",
        ])
    comp_table = Table(comp_rows, colWidths=[4 * cm] + [2.4 * cm] * 5)
    comp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(comp_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(_comparison_chart(selection, lang))
    story.append(Spacer(1, 0.5 * cm))

    # --- Forecast chart -----------------------------------------------
    story.append(Paragraph(T(lang, "report_section_4"), h2))
    story.append(_forecast_chart(history, forecast, lang))
    story.append(Spacer(1, 0.5 * cm))

    # --- Decision-support recommendations --------------------------------
    story.append(Paragraph(T(lang, "report_section_5"), h2))
    if recommendations:
        for rec in recommendations:
            title, detail = render_recommendation(lang, rec)
            story.append(Paragraph(f"<b>{title}</b>", body))
            story.append(Paragraph(detail, body))
            story.append(Spacer(1, 0.2 * cm))
    else:
        story.append(Paragraph(T(lang, "report_no_recommendations"), body))
    story.append(Spacer(1, 0.3 * cm))

    # --- SHAP explanation (if available) -------------------------------
    if importance is not None:
        story.append(Paragraph(T(lang, "report_section_6"), h2))
        shap_rows = [[T(lang, "report_shap_feature_col"), T(lang, "report_shap_mean_col"),
                      T(lang, "report_shap_direction_col")]]
        for feat_name, row in importance.iterrows():
            direction = (T(lang, "report_shap_direction_up") if row["mean_signed_shap"] >= 0
                         else T(lang, "report_shap_direction_down"))
            shap_rows.append([str(feat_name), f"{row['mean_abs_shap']:.4f}", direction])
        shap_table = Table(shap_rows, colWidths=[6 * cm, 4.5 * cm, 4.5 * cm])
        shap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(shap_table)
        story.append(Spacer(1, 0.3 * cm))
        story.append(_importance_chart(importance, lang))
    else:
        story.append(Paragraph(T(lang, "report_shap_unavailable"), body))

    doc.build(story)
    return output_path


def generate_docx_report(output_path: str, dataset_name: str,
                          selection: SelectionResult,
                          history: pd.Series, forecast: pd.Series,
                          importance: pd.DataFrame | None = None,
                          recommendations: list[Recommendation] | None = None,
                          context: dict | None = None,
                          lang: str = "uk") -> str:
    """Build the same report content as `generate_pdf_report`, but as an
    editable .docx file, so tables can be copied/reworked directly in
    Word."""
    doc = Document()
    doc.add_heading(T(lang, "report_title"), level=0)
    doc.add_paragraph(f"{T(lang, 'report_dataset_label')}: {dataset_name}")
    ctx_line = _context_line(context)
    if ctx_line:
        doc.add_paragraph(f"{T(lang, 'report_slice_label')}: {ctx_line}")

    # --- Time-series characteristics -----------------------------------
    doc.add_heading(T(lang, "report_section_1"), level=1)
    f = selection.features
    table = doc.add_table(rows=1, cols=2)
    table.style = "Light Grid Accent 1"
    table.rows[0].cells[0].text = T(lang, "report_metric_col")
    table.rows[0].cells[1].text = T(lang, "report_value_col")
    for name, value in _feature_rows(lang, f):
        row = table.add_row().cells
        row[0].text, row[1].text = name, value

    # --- Adaptive selection reasoning -----------------------------------
    doc.add_heading(T(lang, "report_section_2"), level=1)
    for line in render_reasoning(lang, selection.reasoning):
        doc.add_paragraph(line, style="List Bullet")
    p = doc.add_paragraph()
    p.add_run(T(lang, "report_selected_model").format(model=selection.chosen_model_name)).bold = True

    # --- Model comparison -------------------------------------------------
    doc.add_heading(T(lang, "report_section_3"), level=1)
    comp_table = doc.add_table(rows=1, cols=6)
    comp_table.style = "Light Grid Accent 1"
    headers = ["Model", "MAE", "RMSE", "MAPE %", "sMAPE %", "MASE"]
    for i, h in enumerate(headers):
        comp_table.rows[0].cells[i].text = h
    for r in selection.candidate_results:
        row = comp_table.add_row().cells
        row[0].text = r.model_name
        row[1].text = f"{r.metrics['MAE']:.2f}"
        row[2].text = f"{r.metrics['RMSE']:.2f}"
        row[3].text = f"{r.metrics['MAPE']:.2f}"
        row[4].text = f"{r.metrics['sMAPE']:.2f}"
        row[5].text = f"{r.metrics['MASE']:.3f}"
    doc.add_paragraph()
    doc.add_picture(_fig_buffer(_comparison_chart_fig(selection, lang)), width=Cm(16))

    # --- Forecast chart -----------------------------------------------
    doc.add_heading(T(lang, "report_section_4"), level=1)
    doc.add_picture(_fig_buffer(_forecast_chart_fig(history, forecast, lang)), width=Cm(16))

    # --- Decision-support recommendations --------------------------------
    doc.add_heading(T(lang, "report_section_5"), level=1)
    if recommendations:
        for rec in recommendations:
            title, detail = render_recommendation(lang, rec)
            p = doc.add_paragraph()
            p.add_run(title).bold = True
            doc.add_paragraph(detail)
    else:
        doc.add_paragraph(T(lang, "report_no_recommendations"))

    # --- SHAP explanation (if available) -------------------------------
    doc.add_heading(T(lang, "report_section_6"), level=1)
    if importance is not None:
        imp_table = doc.add_table(rows=1, cols=3)
        imp_table.style = "Light Grid Accent 1"
        imp_table.rows[0].cells[0].text = T(lang, "report_shap_feature_col")
        imp_table.rows[0].cells[1].text = T(lang, "report_shap_mean_col")
        imp_table.rows[0].cells[2].text = T(lang, "report_shap_direction_col")
        for feat_name, row in importance.iterrows():
            direction = (T(lang, "report_shap_direction_up") if row["mean_signed_shap"] >= 0
                         else T(lang, "report_shap_direction_down"))
            cells = imp_table.add_row().cells
            cells[0].text = str(feat_name)
            cells[1].text = f"{row['mean_abs_shap']:.4f}"
            cells[2].text = direction
        doc.add_paragraph()
        doc.add_picture(_fig_buffer(_importance_chart_fig(importance, lang)), width=Cm(16))
    else:
        doc.add_paragraph(T(lang, "report_shap_unavailable_docx"))

    doc.save(output_path)
    return output_path
