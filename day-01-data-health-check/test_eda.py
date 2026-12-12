import numpy as np
import pandas as pd
import pytest

import eda


@pytest.fixture
def df():
    return pd.DataFrame({
        "a": [1, 2, 3, 4, 100, 100],
        "b": [2, 4, 6, 8, 200, 200],          # perfectly correlated with a
        "c": ["x", "y", None, "x", "y", "y"],
        "const": [1] * 6,
    })


def test_column_overview(df):
    out = eda.column_overview(df).set_index("column")
    assert list(out.index) == list(df.columns)
    assert out.loc["c", "non_null"] == 5
    assert out.loc["c", "pct_missing"] == pytest.approx(16.67, abs=0.01)
    assert out.loc["a", "unique"] == 5


def test_duplicate_rows_keeps_first(df):
    d = eda.duplicate_rows(df)
    assert list(d.index) == [5]


def test_iqr_outliers_flags_extreme_value():
    s = pd.DataFrame({"x": [10, 11, 12, 11, 10, 12, 500]})
    out = eda.iqr_outliers(s).iloc[0]
    assert out["outliers"] == 1


def test_iqr_outliers_k_widens_fences():
    s = pd.DataFrame({"x": [10, 11, 12, 11, 10, 12, 20]})
    assert eda.iqr_outliers(s, 1.5)["outliers"].iloc[0] >= eda.iqr_outliers(s, 3.0)["outliers"].iloc[0]


def test_top_correlations_no_self_or_mirror(df):
    out = eda.top_correlations(df[["a", "b", "const"]])
    pairs = {frozenset(p) for p in zip(out["column_a"], out["column_b"])}
    assert len(pairs) == len(out)
    assert all(a != b for a, b in zip(out["column_a"], out["column_b"]))
    assert out.iloc[0]["correlation"] == pytest.approx(1.0)


def test_top_correlations_needs_two_numeric_columns():
    assert eda.top_correlations(pd.DataFrame({"a": [1, 2, 3]})).empty


def test_health_score_clean_data_is_high():
    clean = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) ** 0.5 % 7})
    assert eda.health_score(clean)["score"] >= 85


def test_health_score_penalises_problems(df):
    h = eda.health_score(df)
    assert h["score"] < 85
    assert any("duplicate" in i for i in h["issues"])
    assert any("Constant" in i for i in h["issues"])


def test_health_score_empty_frame():
    assert eda.health_score(pd.DataFrame())["score"] == 0


def test_duplicates_never_safe():
    base = pd.DataFrame({"a": np.arange(200.0), "b": np.arange(200.0) ** 0.5 % 7})
    h = eda.health_score(pd.concat([base, base.iloc[:1]], ignore_index=True))
    assert h["verdict"] != "Safe to report on"
