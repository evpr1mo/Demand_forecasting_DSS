"""
Data loading and cleaning layer of the DSS.

Responsible for turning user-provided CSV file into a clean,
regularly-spaced pandas Series indexed by date, which is the single input
contract that every downstream module (feature extraction, models,
explainer, report) relies on.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


class DataLoadError(ValueError):
    """Raised when the uploaded file cannot be interpreted as a time series."""


# Older pandas frequency aliases mapped to their current equivalents
# (pandas >= 2.2 deprecated "M"/"Q"/"Y" in favor of "ME"/"QE"/"YE" for
# period-end offsets). Keeping this map lets the rest of the app (and
# the GUI dropdown) keep using the short, familiar "M"/"Q"/"Y" labels.
_FREQ_ALIASES = {"M": "ME", "Q": "QE", "Y": "YE", "A": "YE"}


def _normalize_freq(freq: str) -> str:
    """Translate a possibly-deprecated frequency alias to a valid one."""
    return _FREQ_ALIASES.get(freq.upper(), freq)


def load_csv(file_or_path) -> pd.DataFrame:
    """Read a CSV file into a raw DataFrame without assuming column names.

    Args:
        file_or_path: a path string or a file-like object (e.g. from a
            Streamlit file uploader).

    Returns:
        The raw DataFrame, unmodified except for whitespace-stripped
        column names.
    """
    df = pd.read_csv(file_or_path)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise DataLoadError("The uploaded file contains no rows.")
    return df


def build_series(df: pd.DataFrame, date_col: str, value_col: str,
                  freq: str = "D") -> pd.Series:
    """Convert two raw columns into a clean, regularly-spaced demand series.

    Steps performed:
      1. Parse dates and coerce the value column to numeric.
      2. Drop rows that fail to parse (with a tolerance check).
      3. Resample to the requested frequency by summation — e.g. for
         "W" every transaction falling inside a given week is summed
         into that week's total. This is done with `resample()`
      4. Any resulting gap inside the date range (a period with no
         matching transactions at all) is filled with 0, which is the
         standard convention in demand forecasting (no demand recorded
         that period).

    Args:
        df: raw DataFrame as returned by `load_csv`.
        date_col: name of the column containing dates.
        value_col: name of the column containing demand/sales values.
        freq: pandas frequency string, e.g. "D", "W", "M" .

    Returns:
        A pandas Series of demand values, indexed by a complete
        DatetimeIndex at the requested frequency, sorted ascending.
    """
    working = df[[date_col, value_col]].copy()
    working[date_col] = pd.to_datetime(working[date_col], errors="coerce")
    working[value_col] = pd.to_numeric(working[value_col], errors="coerce")

    n_before = len(working)
    working = working.dropna(subset=[date_col, value_col])
    n_after = len(working)
    if n_after == 0:
        raise DataLoadError(
            "Could not parse any valid (date, value) pairs from the "
            "selected columns. Please check the column selection."
        )
    if n_after < 0.5 * n_before:
        raise DataLoadError(
            f"More than half of the rows ({n_before - n_after}/{n_before}) "
            "could not be parsed as valid date/value pairs. Please verify "
            "the column selection and data format."
        )

    freq = _normalize_freq(freq)

    series = (
        working.set_index(date_col)[value_col]
        .sort_index()
        .resample(freq)
        .sum()
    )
    # resample() already produces a complete, regularly-spaced index over
    # the observed date range; any still-missing values (e.g. a period
    # with zero matching rows) become NaN and are filled with 0.
    series = series.fillna(0.0)
    series.index.name = "date"
    series.name = "demand"
    return series


def train_test_split_series(series: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Split a series into train/test parts, holding out the last `horizon` points."""
    if horizon <= 0 or horizon >= len(series):
        raise DataLoadError(
            f"Forecast horizon ({horizon}) must be smaller than the series "
            f"length ({len(series)})."
        )
    return series.iloc[:-horizon], series.iloc[-horizon:]
