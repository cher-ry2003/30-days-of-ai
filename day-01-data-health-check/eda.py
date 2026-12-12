"""Core data health checks. You write these. Each returns a pandas DataFrame
(or dict) that app.py displays."""
import pandas as pd


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: name, dtype, non-null count, % missing, # unique."""
    # TODO
    raise NotImplementedError


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows that are exact duplicates of an earlier row."""
    # TODO
    raise NotImplementedError


def iqr_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """For each numeric column: Q1, Q3, IQR, lower/upper fence, outlier count."""
    # TODO
    raise NotImplementedError


def top_correlations(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The n strongest pairwise correlations between numeric columns
    (by absolute value), without self-pairs or repeated pairs."""
    # TODO
    raise NotImplementedError


def health_score(df: pd.DataFrame) -> dict:
    """Optional: a 0-100 score plus a short list of plain-language issues."""
    # TODO
    raise NotImplementedError
