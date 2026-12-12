"""Day 1: Data Health Check. Upload a CSV and see if it's safe to report on."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import eda

SAMPLE = Path(__file__).parent / "sample_data" / "sales_export.csv"

st.set_page_config(page_title="Data Health Check", layout="wide")
st.title("Data Health Check")
st.caption("Upload a CSV export and find problems before they reach a report or a model.")


@st.cache_data
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


uploaded = st.file_uploader("Upload a CSV", type="csv")
if uploaded is not None:
    df = load_csv(uploaded)
elif SAMPLE.exists() and st.toggle("Use the sample sales export", value=True):
    df = load_csv(SAMPLE)
else:
    st.info("Upload a CSV, or run `python make_sample.py` to create sample data.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

with st.expander("Preview", expanded=False):
    st.dataframe(df.head(50), use_container_width=True)


def show(title, fn, *args):
    st.subheader(title)
    try:
        st.dataframe(fn(df, *args), use_container_width=True)
    except NotImplementedError:
        st.warning(f"`{fn.__name__}` isn't written yet (see eda.py).")


tab_overview, tab_dupes, tab_outliers, tab_corr, tab_dist = st.tabs(
    ["Columns", "Duplicates", "Outliers", "Correlations", "Distributions"]
)
with tab_overview:
    show("Column overview", eda.column_overview)
with tab_dupes:
    show("Duplicate rows", eda.duplicate_rows)
with tab_outliers:
    k = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.5)
    show("Outliers (IQR rule)", eda.iqr_outliers, k)
with tab_corr:
    show("Strongest correlations", eda.top_correlations)
with tab_dist:
    numeric_cols = df.select_dtypes("number").columns.tolist()
    if numeric_cols:
        col = st.selectbox("Column", numeric_cols)
        st.plotly_chart(px.histogram(df, x=col, nbins=40), use_container_width=True)
        st.plotly_chart(px.box(df, y=col), use_container_width=True)
    else:
        st.write("No numeric columns found.")
