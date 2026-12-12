"""Core data health checks.

Every function takes a DataFrame and returns a DataFrame (or dict) that
app.py renders. No Streamlit imports here, so everything is unit-testable.
"""
import numpy as np
import pandas as pd

HIGH_CORR = 0.95  # |r| above this suggests redundant columns


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: name, dtype, non-null count, % missing, # unique."""
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).to_numpy(),
            "non_null": df.notna().sum().to_numpy(),
            "pct_missing": (df.isna().mean() * 100).round(2).to_numpy(),
            "unique": df.nunique().to_numpy(),
        }
    )


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that are exact duplicates of an earlier row (first copy is kept)."""
    return df[df.duplicated(keep="first")]


def iqr_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """For each numeric column: Q1, Q3, IQR, lower/upper fence, outlier count."""
    cols = ["column", "q1", "q3", "iqr", "lower_fence", "upper_fence", "outliers", "pct_outliers"]
    rows = []
    for col in df.select_dtypes("number").columns:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append((col, q1, q3, iqr, lo, hi, n_out, round(n_out / len(s) * 100, 2)))
    return pd.DataFrame(rows, columns=cols)


def top_correlations(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The n strongest pairwise correlations between numeric columns
    (by absolute value), with no self-pairs and no mirrored duplicates."""
    cols = ["column_a", "column_b", "correlation"]
    corr = df.select_dtypes("number").corr()
    if corr.shape[0] < 2:
        return pd.DataFrame(columns=cols)
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("correlation").reset_index()
    pairs.columns = cols
    order = pairs["correlation"].abs().sort_values(ascending=False).index
    return pairs.loc[order].head(n).reset_index(drop=True).round({"correlation": 3})


def health_score(df: pd.DataFrame) -> dict:
    """A 0-100 score, a verdict, and plain-language issues.

    Penalties are capped per check so one bad problem can't hide the others.
    """
    if df.empty:
        return {"score": 0, "verdict": "No data", "issues": ["The file has no rows."]}

    issues, penalty = [], 0.0

    missing_pct = df.isna().to_numpy().mean() * 100
    if missing_pct > 0:
        worst = df.isna().mean().idxmax()
        penalty += min(missing_pct * 2, 30)
        issues.append(
            f"{missing_pct:.1f}% of all cells are empty (worst column: "
            f"'{worst}', {df[worst].isna().mean() * 100:.1f}% missing)."
        )

    dupes = int(df.duplicated().sum())
    if dupes:
        dupe_pct = dupes / len(df) * 100
        penalty += min(dupe_pct * 3, 25)
        issues.append(f"{dupes} exact duplicate rows ({dupe_pct:.1f}%) will double-count in totals.")

    out = iqr_outliers(df)
    if not out.empty and out["outliers"].sum():
        hit = out[out["outliers"] > 0]
        penalty += min(hit["pct_outliers"].mean() * 2, 20)
        names = ", ".join(f"'{c}' ({n})" for c, n in zip(hit["column"], hit["outliers"]))
        issues.append(f"Outliers by the IQR rule: {names}. Check for typos or unit errors.")

    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        penalty += min(len(constant) * 5, 10)
        issues.append(f"Constant columns carry no information: {', '.join(constant)}.")

    corr = top_correlations(df, n=len(df.columns) ** 2)
    strong = corr[corr["correlation"].abs() >= HIGH_CORR] if not corr.empty else corr
    if not strong.empty:
        penalty += min(len(strong) * 3, 10)
        pairs = ", ".join(f"{a}~{b} ({r})" for a, b, r in strong.itertuples(index=False))
        issues.append(f"Near-duplicate numeric columns (|r| >= {HIGH_CORR}): {pairs}.")

    score = int(round(max(0, 100 - penalty)))
    verdict = "Safe to report on" if score >= 85 else "Fix before reporting" if score >= 60 else "Do not report yet"
    if dupes and verdict == "Safe to report on":
        verdict = "Fix before reporting"  # duplicates silently inflate totals, never "safe"
    return {"score": score, "verdict": verdict, "issues": issues or ["No issues found."]}
