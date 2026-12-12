"""Day 1: Data Health Check. Upload a CSV and see if it's safe to report on."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import eda

SAMPLE = Path(__file__).parent / "sample_data" / "sales_export.csv"

st.set_page_config(page_title="Data Health Check", page_icon="🩺", layout="wide")
st.title("🩺 Data Health Check")
st.caption("Upload a CSV export and find problems before they reach a report or a model.")


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


# ---- Load data -------------------------------------------------------------
uploaded = st.file_uploader("Upload a CSV", type="csv")
if uploaded is not None:
    try:
        df = load_csv(uploaded)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error(f"Couldn't read that file as a CSV: {exc}")
        st.stop()
elif SAMPLE.exists() and st.toggle("Use the sample sales export", value=True):
    df = load_csv(SAMPLE)
else:
    st.info("Upload a CSV, or run `python make_sample.py` to create sample data.")
    st.stop()

if df.empty:
    st.error("This file has headers but no rows.")
    st.stop()

# ---- Verdict ---------------------------------------------------------------
health = eda.health_score(df)
icon = "✅" if health["score"] >= 85 else "⚠️" if health["score"] >= 60 else "🛑"

score_col, issues_col = st.columns([1, 3])
with score_col:
    st.metric("Health score", f"{health['score']} / 100")
    st.markdown(f"### {icon} {health['verdict']}")
with issues_col:
    st.markdown("**What needs attention**")
    for issue in health["issues"]:
        st.markdown(f"- {issue}")

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

with st.expander("Preview (first 50 rows)"):
    st.dataframe(df.head(50), width="stretch")

# ---- Tabs ------------------------------------------------------------------
tab_cols, tab_dupes, tab_out, tab_corr, tab_dist = st.tabs(
    ["Columns", "Duplicates", "Outliers", "Correlations", "Distributions"]
)

with tab_cols:
    overview = eda.column_overview(df)
    st.dataframe(
        overview,
        width="stretch",
        hide_index=True,
        column_config={
            "pct_missing": st.column_config.ProgressColumn(
                "% missing", min_value=0, max_value=100, format="%.1f%%"
            )
        },
    )

with tab_dupes:
    dupes = eda.duplicate_rows(df)
    if dupes.empty:
        st.success("No duplicate rows.")
    else:
        st.warning(f"{len(dupes)} rows repeat an earlier row ({len(dupes) / len(df):.1%}).")
        st.dataframe(dupes, width="stretch")
        st.download_button("Download duplicates", csv_bytes(dupes), "duplicates.csv", "text/csv")
        st.download_button(
            "Download de-duplicated data",
            csv_bytes(df.drop_duplicates()),
            "deduplicated.csv",
            "text/csv",
        )

with tab_out:
    k = st.slider("IQR multiplier (higher = more tolerant)", 1.0, 3.0, 1.5, 0.5)
    outliers = eda.iqr_outliers(df, k)
    if outliers.empty:
        st.write("No numeric columns found.")
    else:
        st.dataframe(outliers, width="stretch", hide_index=True)

with tab_corr:
    n_pairs = st.slider("Pairs to show", 3, 15, 5)
    top = eda.top_correlations(df, n_pairs)
    if top.empty:
        st.write("Need at least two numeric columns.")
    else:
        st.dataframe(top, width="stretch", hide_index=True)
        corr = df.select_dtypes("number").corr()
        st.plotly_chart(
            px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f"),
            use_container_width=True,
        )

with tab_dist:
    numeric_cols = df.select_dtypes("number").columns.tolist()
    if numeric_cols:
        col = st.selectbox("Column", numeric_cols)
        left, right = st.columns(2)
        left.plotly_chart(px.histogram(df, x=col, nbins=40), use_container_width=True)
        right.plotly_chart(px.box(df, y=col), use_container_width=True)
    else:
        st.write("No numeric columns found.")
