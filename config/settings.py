"""
Application-wide configuration: constants and the UK/EN translation
dictionary used by the GUI (app.py). Keeping all user-facing strings in
one place makes the two-language interface easy to maintain and extend.
"""

# Names of the candidate forecasting models used across the whole system.
MODEL_LIGHTGBM = "LightGBM"
MODEL_CATBOOST = "CatBoost"
MODEL_PROPHET = "Prophet"
MODEL_NAIVE = "SeasonalNaive/Croston"

ALL_MODELS = [MODEL_LIGHTGBM, MODEL_CATBOOST, MODEL_PROPHET, MODEL_NAIVE]

# Demand pattern categories (Syntetos & Boylan classification). These are
# technical/statistical terms and are deliberately kept untranslated in
# both languages (much like "smooth" / "erratic" stay in English in the
# Ukrainian interface too) — only the surrounding labels are localized.
PATTERN_SMOOTH = "smooth"
PATTERN_ERRATIC = "erratic"
PATTERN_INTERMITTENT = "intermittent"
PATTERN_LUMPY = "lumpy"

# Default forecasting horizon (in periods) used across the app.
DEFAULT_HORIZON = 30

# Number of folds used in rolling-origin time-series cross-validation.
DEFAULT_CV_FOLDS = 3

# Sensible horizon defaults/bounds per series frequency. There is no
# single "correct" forecast horizon — but as a rule of thumb it should
# not exceed roughly 1-2 seasonal cycles nor ~20-25% of the available
# history, since forecast uncertainty compounds the further out you
# look. These bounds are used to set the horizon slider's range/default
# per frequency; the actual max is still further capped by the loaded
# series' length (see app.py).
HORIZON_DEFAULTS = {
    "D": {"default": 14, "min": 7, "max": 90},
    "W": {"default": 8, "min": 4, "max": 26},
    "M": {"default": 3, "min": 1, "max": 12},
}

# --- Author / project attribution shown in the sidebar. -----------------
# Edit the "uk" / "en" values below with your own name and faculty/
# institute, in both languages. Whatever you put here will automatically
# switch together with the rest of the interface when the user toggles
# the language selector.
AUTHOR_NAME = {
    "uk": "Євгеній Приймак, група КА51мп",
    "en": "Yevhenii Pryimak, group KA51mp",
}
AUTHOR_INFO = {
    "uk": "Магістерська дисертація, каф. ММСА, ІПСА (124), КПІ ім. Ігоря Сікорського, 2026",
    "en": "Master's thesis, MMSA, IASA (124), Igor Sikorsky Kyiv Polytechnic Institute, 2026",
}

# ---------------------------------------------------------------------
# UK / EN translation dictionary.
# Usage in the GUI: T(lang, "key") -> localized string.
# Usage for templated strings (reasoning bullets, recommendations, report
# sections): T(lang, "key").format(**params) -> localized, filled-in string.
# ---------------------------------------------------------------------
TRANSLATIONS = {
    # --- General / navigation -------------------------------------------
    "app_title": {
        "uk": "СППР прогнозування попиту з адаптивним вибором моделей",
        "en": "Demand Forecasting DSS with Adaptive Model Selection",
    },
    "sidebar_language": {"uk": "Мова інтерфейсу", "en": "Interface language"},
    "author_label": {"uk": "Автор", "en": "Author"},
    "tab_data": {"uk": "1. Дані", "en": "1. Data"},
    "tab_analysis": {"uk": "2. Адаптивний вибір моделі", "en": "2. Adaptive model selection"},
    "tab_results": {"uk": "3. Результати", "en": "3. Results"},
    "tab_report_new": {"uk": "4. Звіт і рекомендації", "en": "4. Report & recommendations"},

    # --- Tab 1: data --------------------------------------------------------
    "upload_prompt": {"uk": "Завантажте CSV-файл з часовим рядом попиту",
                       "en": "Upload a CSV file with a demand time series"},
    "date_col": {"uk": "Колонка з датою", "en": "Date column"},
    "value_col": {"uk": "Колонка зі значенням попиту", "en": "Demand value column"},
    "freq_label": {"uk": "Періодичність ряду", "en": "Series frequency"},
    "freq_daily": {"uk": "Щоденна", "en": "Daily"},
    "freq_weekly": {"uk": "Щотижнева", "en": "Weekly"},
    "freq_monthly": {"uk": "Щомісячна", "en": "Monthly"},
    "filter_cols_label": {"uk": "Фільтрувати за колонками (опційно)",
                           "en": "Filter by columns (optional)"},
    "filter_context_caption": {"uk": "Прогноз буде побудовано для зрізу:",
                                "en": "Forecast will be built for the slice:"},
    "build_series_button": {"uk": "OK", "en": "OK"},
    "empty_filter_error": {"uk": "Обрана комбінація фільтрів не має жодного відповідного рядка.",
                            "en": "The selected filter combination has no matching rows."},
    "series_loaded_success": {"uk": "{col}: завантажено {n} періодів ({start} → {end}).",
                               "en": "{col}: {n} periods loaded ({start} → {end})."},

    # --- Tab 2: adaptive model selection -------------------------------
    "no_data_warning": {"uk": "Спочатку завантажте дані на вкладці «Дані».",
                         "en": "Please upload data in the 'Data' tab first."},
    "horizon_label": {"uk": "Горизонт прогнозування (періодів)", "en": "Forecast horizon (periods)"},
    "run_analysis": {"uk": "Проаналізувати ряд і обрати модель", "en": "Analyze series and select model"},
    "tuning_note": {"uk": "Автоматичне налаштування гіперпараметрів обраної моделі...",
                    "en": "Automatically tuning the selected model's hyperparameters..."},
    "cv_warning": {"uk": "⚠️ Замало даних для повноцінної крос-валідації — використано лише "
                         "одне контрольне розбиття (train/test). Результати можуть бути менш стійкими.",
                   "en": "⚠️ Not enough data for full cross-validation — a single train/test "
                         "holdout split was used instead. Results may be less stable."},
    "features_header": {"uk": "Характеристики часового ряду", "en": "Time-series characteristics"},
    "pattern_label": {"uk": "Тип попиту", "en": "Demand pattern"},
    "seasonality_label": {"uk": "Сезонність", "en": "Seasonality"},
    "trend_label": {"uk": "Тренд", "en": "Trend"},
    "chosen_model_header": {"uk": "Обрана СППР модель", "en": "DSS-selected model"},
    "tuned_params_header": {"uk": "Підібрані гіперпараметри", "en": "Tuned hyperparameters"},
    "reasoning_header": {"uk": "Обґрунтування вибору", "en": "Selection rationale"},

    # --- Tab 3: results ----------------------------------------------------
    "no_analysis_warning": {"uk": "Спочатку виконайте аналіз на вкладці «Адаптивний вибір моделі».",
                             "en": "Please run the analysis in the 'Adaptive model selection' tab first."},
    "forecast_header": {"uk": "Прогноз попиту", "en": "Demand forecast"},
    "comparison_header": {"uk": "Порівняння моделей-кандидатів", "en": "Candidate model comparison"},
    "shap_header": {"uk": "Пояснення прогнозу (SHAP)", "en": "Forecast explanation (SHAP)"},
    "shap_table_header": {"uk": "Значення важливості ознак (SHAP)", "en": "Feature importance values (SHAP)"},
    "download_model": {"uk": "Завантажити навчену модель (.joblib)", "en": "Download trained model (.joblib)"},

    # --- Tab 4: report & recommendations --------------------------------
    "recommendations_header": {"uk": "Рекомендації СППР", "en": "DSS recommendations"},
    "no_recommendations": {"uk": "Рекомендації ще не сформовано.",
                            "en": "Recommendations not generated yet."},
    "generate_report": {"uk": "Згенерувати звіт", "en": "Generate report"},
    "download_report": {"uk": "Завантажити PDF-звіт", "en": "Download PDF report"},
    "download_pdf": {"uk": "Завантажити PDF-звіт", "en": "Download PDF report"},
    "download_docx": {"uk": "Завантажити Word-звіт (.docx)", "en": "Download Word report (.docx)"},
    "report_preview_header": {"uk": "Попередній перегляд звіту", "en": "Report preview"},

    # ---------------------------------------------------------------------
    # Adaptive-selection reasoning templates (core/model_selector.py builds
    # a list of {"key":..., "params":...} items; render_reasoning() below
    # turns them into localized bullet strings on demand).
    # ---------------------------------------------------------------------
    "reason_pattern": {
        "uk": "Тип попиту класифіковано як «{pattern}» (ADI={adi:.2f}, CV²={cv2:.2f}).",
        "en": "Demand pattern classified as '{pattern}' (ADI={adi:.2f}, CV²={cv2:.2f}).",
    },
    "reason_seasonality_trend": {
        "uk": "Сила сезонності = {seasonality:.2f}, сила тренду = {trend:.2f} "
              "(визначений сезонний період = {period}).",
        "en": "Seasonality strength = {seasonality:.2f}, trend strength = {trend:.2f} "
              "(inferred seasonal period = {period}).",
    },
    "reason_history_length": {
        "uk": "Довжина історії = {n_periods} періодів (~{n_cycles:.1f} сезонних циклів).",
        "en": "History length = {n_periods} periods (~{n_cycles:.1f} seasonal cycles).",
    },
    "reason_excluded": {
        "uk": "Виключено {model}: {reason}",
        "en": "Excluded {model}: {reason}",
    },
    "reason_selection_summary": {
        "uk": "Серед залишених кандидатів {candidates}, ковзна крос-валідація "
              "({n_folds} фолдів) обрала «{chosen}» з найнижчим середнім MASE = {mase:.3f}.",
        "en": "Among remaining candidates {candidates}, rolling-origin "
              "cross-validation ({n_folds} folds) selected '{chosen}' with the "
              "lowest average MASE = {mase:.3f}.",
    },
    # Exclusion reason sub-templates (referenced via "reason" param above).
    "excl_reason_intermittent": {
        "uk": "тип попиту — «{pattern}» (багато періодів з нульовим попитом); "
              "припущення Prophet про неперервну сезонну декомпозицію тут не виконується.",
        "en": "demand pattern is '{pattern}' (many zero-demand periods); Prophet's "
              "continuous seasonal decomposition assumption does not hold for "
              "intermittent/lumpy demand.",
    },
    "excl_reason_short_for_prophet": {
        "uk": "історія охоплює лише {n_cycles:.1f} сезонних циклів (< {min_cycles} "
              "необхідних); недостатньо даних для надійної оцінки сезонної "
              "складової Prophet.",
        "en": "history covers only {n_cycles:.1f} seasonal cycles (< {min_cycles} "
              "required); not enough data to reliably estimate Prophet's seasonal "
              "component.",
    },
    "excl_reason_short_for_trees": {
        "uk": "доступно лише {n_periods} періодів історії; замало для побудови "
              "надійних лагових/ковзних ознак.",
        "en": "only {n_periods} periods of history are available; too short to "
              "build reliable lag/rolling-window features.",
    },

    # ---------------------------------------------------------------------
    # Recommendation templates (core/recommendation_engine.py builds
    # structured Recommendation objects; render_recommendation() below
    # turns them into localized (title, detail) strings on demand).
    # ---------------------------------------------------------------------
    "rec_title_growth": {"uk": "Очікується зростання попиту", "en": "Growth in demand expected"},
    "rec_detail_growth": {
        "uk": "Прогнозований середній попит за наступні {horizon} період(и) на "
              "{pct_change:.1f}% вищий за середній за останній порівнюваний період "
              "({forecast_mean:.1f} проти {recent_mean:.1f}). Варто заздалегідь "
              "збільшити обсяги закупівлі/поповнення, щоб уникнути дефіциту.",
        "en": "The forecasted average demand over the next {horizon} period(s) "
              "is {pct_change:.1f}% higher than the average over the last "
              "comparable period ({forecast_mean:.1f} vs {recent_mean:.1f}). "
              "Consider increasing purchase/replenishment volumes ahead of time "
              "to avoid stockouts.",
    },
    "rec_title_decline": {"uk": "Очікується спад попиту", "en": "Decline in demand expected"},
    "rec_detail_decline": {
        "uk": "Прогнозований середній попит за наступні {horizon} період(и) на "
              "{pct_change_abs:.1f}% нижчий за середній за останній порівнюваний "
              "період ({forecast_mean:.1f} проти {recent_mean:.1f}). Варто "
              "зменшити обсяги нових замовлень, щоб уникнути затоварення.",
        "en": "The forecasted average demand over the next {horizon} period(s) "
              "is {pct_change_abs:.1f}% lower than the average over the last "
              "comparable period ({forecast_mean:.1f} vs {recent_mean:.1f}). "
              "Consider reducing new order volumes to avoid overstock.",
    },
    "rec_title_stable": {"uk": "Стабільний попит", "en": "Stable demand"},
    "rec_detail_stable": {
        "uk": "Прогнозований середній попит ({forecast_mean:.1f}) відрізняється "
              "від останнього порівнюваного періоду ({recent_mean:.1f}) менш ніж "
              "на {threshold:.0f}% — суттєвого коригування обсягів закупівлі не "
              "потребується.",
        "en": "The forecasted average demand ({forecast_mean:.1f}) differs from "
              "the last comparable period ({recent_mean:.1f}) by less than "
              "{threshold:.0f}% — no major adjustment to purchase volumes is "
              "indicated.",
    },
    "rec_title_uncertainty": {"uk": "Підвищена невизначеність попиту", "en": "Elevated demand uncertainty"},
    "rec_detail_uncertainty": {
        "uk": "Тип попиту класифіковано як «{pattern}», варіативність прогнозу "
              "CV={forecast_cv:.2f}. Варто тримати вищий буфер страхового запасу "
              "та частіше переглядати рівні запасів (наприклад, щотижня замість "
              "щомісяця).",
        "en": "Demand pattern classified as '{pattern}', forecast variability "
              "CV={forecast_cv:.2f}. Consider keeping a higher safety stock "
              "buffer and reviewing inventory levels more frequently (e.g. "
              "weekly instead of monthly).",
    },
    "rec_title_stable_dynamics": {"uk": "Стабільна, передбачувана динаміка", "en": "Stable, predictable dynamics"},
    "rec_detail_stable_dynamics": {
        "uk": "Варіативність прогнозу низька (CV={forecast_cv:.2f}). Стандартного "
              "рівня страхового запасу та менш частого циклу перегляду "
              "(наприклад, кожні 2-4 тижні) має бути достатньо.",
        "en": "Forecast variability is low (CV={forecast_cv:.2f}). A standard "
              "safety stock level and a less frequent review cycle (e.g. every "
              "2-4 weeks) should be sufficient.",
    },
    "rec_title_peak": {"uk": "Пік попиту в межах горизонту прогнозування", "en": "Demand peak within the forecast horizon"},
    "rec_detail_peak": {
        "uk": "Найвищий очікуваний попит ({peak_value:.1f}) припадає на "
              "{peak_date}, що на {peak_pct:.0f}% вище середнього прогнозованого "
              "рівня. Заплануйте поповнення запасів заздалегідь до цієї дати.",
        "en": "The highest expected demand ({peak_value:.1f}) falls on "
              "{peak_date}, {peak_pct:.0f}% above the average forecasted level. "
              "Plan replenishment so stock is available ahead of this date.",
    },
    "rec_title_confidence": {
        "uk": "Впевненість прогнозу: {level}",
        "en": "Forecast confidence: {level}",
    },
    "rec_detail_confidence": {
        "uk": "Обрана модель «{model}» досягла MASE={mase:.2f} (відносно наївного "
              "базового методу). Рекомендація: {advice}",
        "en": "The selected model '{model}' achieved MASE={mase:.2f} (relative to "
              "a naive baseline). Recommendation: {advice}",
    },
    "confidence_level_high": {"uk": "висока", "en": "high"},
    "confidence_level_medium": {"uk": "середня", "en": "medium"},
    "confidence_level_low": {"uk": "низька", "en": "low"},
    "confidence_advice_high": {
        "uk": "автоматичний прогноз можна безпосередньо використовувати для рішень щодо закупівель.",
        "en": "the automated forecast can be relied on directly for purchasing decisions.",
    },
    "confidence_advice_medium": {
        "uk": "поєднуйте прогноз з експертним/ручним переглядом, перш ніж на нього покладатися.",
        "en": "combine the forecast with expert/manual review before committing to it.",
    },
    "confidence_advice_low": {
        "uk": "використовуйте прогноз лише як орієнтовний і більше покладайтеся на ручний контроль запасів.",
        "en": "use the forecast only as a rough guide and rely more on manual stock control.",
    },
    "rec_title_seasonality": {"uk": "Виявлено стійку сезонність", "en": "Persistent seasonality detected"},
    "rec_detail_seasonality": {
        "uk": "Сила сезонності = {seasonality:.2f} з оціненим періодом "
              "{period} періодів. Узгодьте планування поповнення запасів і "
              "промоакцій із цим повторюваним циклом (наприклад, плануйте "
              "поповнення заздалегідь перед сезонним піком).",
        "en": "Seasonal strength = {seasonality:.2f} with an estimated period of "
              "{period} periods. Align replenishment and promotion planning with "
              "this recurring cycle (e.g. schedule restocking ahead of the "
              "recurring seasonal peak).",
    },

    # ---------------------------------------------------------------------
    # Report generator (PDF/DOCX) sections and chart text.
    # ---------------------------------------------------------------------
    "report_title": {"uk": "СППР прогнозування попиту — звіт з аналізу",
                      "en": "Demand Forecasting DSS — Analysis Report"},
    "report_dataset_label": {"uk": "Набір даних", "en": "Dataset"},
    "report_slice_label": {"uk": "Прогнозований зріз", "en": "Forecasted slice"},
    "report_section_1": {"uk": "1. Характеристики часового ряду", "en": "1. Time-Series Characteristics"},
    "report_section_2": {"uk": "2. Обґрунтування адаптивного вибору моделі",
                          "en": "2. Adaptive Model Selection Reasoning"},
    "report_section_3": {"uk": "3. Порівняння моделей-кандидатів", "en": "3. Candidate Model Comparison"},
    "report_section_4": {"uk": "4. Підсумковий прогноз", "en": "4. Final Forecast"},
    "report_section_5": {"uk": "5. Рекомендації СППР", "en": "5. DSS Recommendations"},
    "report_section_6": {"uk": "6. Пояснення прогнозу (важливість ознак SHAP)",
                          "en": "6. Forecast Explanation (SHAP feature importance)"},
    "report_metric_col": {"uk": "Показник", "en": "Metric"},
    "report_value_col": {"uk": "Значення", "en": "Value"},
    "report_metric_periods": {"uk": "Кількість періодів (довжина історії)", "en": "Periods (history length)"},
    "report_metric_zero_periods": {"uk": "Періодів з нульовим попитом", "en": "Zero-demand periods"},
    "report_metric_mean_demand": {"uk": "Середній попит", "en": "Mean demand"},
    "report_metric_cv": {"uk": "Коефіцієнт варіації (CV)", "en": "Coefficient of variation (CV)"},
    "report_metric_adi": {"uk": "ADI (середній інтервал попиту)", "en": "ADI (average demand interval)"},
    "report_metric_cv2": {"uk": "CV² (ненульовий попит)", "en": "CV² (non-zero demand)"},
    "report_metric_pattern": {"uk": "Тип попиту (Syntetos–Boylan)", "en": "Demand pattern (Syntetos–Boylan)"},
    "report_metric_seasonality": {"uk": "Сила сезонності", "en": "Seasonality strength"},
    "report_metric_trend": {"uk": "Сила тренду", "en": "Trend strength"},
    "report_metric_seasonal_period": {"uk": "Використаний сезонний період", "en": "Seasonal period used"},
    "report_selected_model": {"uk": "Обрана модель: {model}", "en": "Selected model: {model}"},
    "report_no_recommendations": {"uk": "Для цього запуску не було сформовано рекомендацій.",
                                   "en": "No recommendations were generated for this run."},
    "report_shap_feature_col": {"uk": "Ознака", "en": "Feature"},
    "report_shap_mean_col": {"uk": "Середнє |SHAP значення|", "en": "Mean |SHAP value|"},
    "report_shap_direction_col": {"uk": "Середній напрям впливу", "en": "Average direction"},
    "report_shap_direction_up": {"uk": "збільшує прогноз", "en": "increases forecast"},
    "report_shap_direction_down": {"uk": "зменшує прогноз", "en": "decreases forecast"},
    "report_shap_unavailable": {
        "uk": "6. Пояснення прогнозу: недоступне для обраної моделі (SHAP "
              "обчислюється лише для деревоподібних моделей: LightGBM, CatBoost).",
        "en": "6. Forecast Explanation: not available for the selected model "
              "(SHAP is only computed for tree-based models: LightGBM, CatBoost).",
    },
    "report_shap_unavailable_docx": {
        "uk": "Недоступне для обраної моделі (SHAP обчислюється лише для "
              "деревоподібних моделей: LightGBM, CatBoost).",
        "en": "Not available for the selected model (SHAP is only computed "
              "for tree-based models: LightGBM, CatBoost).",
    },

    # --- Chart text (Plotly on-screen charts + Matplotlib report charts) --
    "chart_history": {"uk": "Історія", "en": "History"},
    "chart_forecast": {"uk": "Прогноз", "en": "Forecast"},
    "chart_date_axis": {"uk": "Дата", "en": "Date"},
    "chart_demand_axis": {"uk": "Попит", "en": "Demand"},
    "chart_mase_axis": {"uk": "MASE (менше — краще)", "en": "MASE (lower is better)"},
    "chart_shap_axis": {"uk": "Середнє |SHAP значення| (зелений = збільшує прогноз, червоний = зменшує)",
                         "en": "Mean |SHAP value|  (green = increases forecast, red = decreases it)"},
    "chart_forecast_title": {"uk": "Прогноз попиту", "en": "Demand Forecast"},
    "chart_comparison_title": {"uk": "Порівняння моделей-кандидатів", "en": "Candidate Model Comparison"},
    "chart_importance_title": {"uk": "Важливість ознак (SHAP)", "en": "Feature Importance (SHAP)"},
}


def T(lang: str, key: str) -> str:
    """Return the localized string for `key` in language `lang` ('uk' or 'en')."""
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key
    return entry.get(lang, entry.get("en", key))
