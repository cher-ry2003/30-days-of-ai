# Day 1: Data Health Check

**Problem:** Analysts routinely build reports on exports nobody has checked. Hidden duplicates double-count revenue, missing values skew averages, and one typo (900 units instead of 9) can swamp a chart. This app answers one question in seconds: *is this data safe to report on?*

Upload any CSV and get:

- **A 0-100 health score and verdict** with the specific issues in plain English
- **Column overview**: dtype, non-null count, % missing, unique values
- **Duplicate rows**, with downloads of the duplicates or a de-duplicated file
- **Outliers** by the IQR rule, with an adjustable multiplier
- **Strongest correlations**, plus a heatmap, to spot redundant columns
- **Distributions**: histogram and box plot per numeric column

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python make_sample.py      # creates a messy synthetic sales export
streamlit run app.py
python -m pytest           # optional: run the tests
```

## How the score works

Start at 100 and subtract capped penalties for missing cells, duplicate rows, IQR outliers, constant columns, and near-duplicate (|r| >= 0.95) numeric columns. Caps stop one problem from hiding the rest. Any duplicate rows cap the verdict at "Fix before reporting", because duplicates silently inflate totals.

## Layout

| File | Purpose |
| --- | --- |
| `eda.py` | Pure pandas checks, no Streamlit, fully unit-tested |
| `app.py` | Streamlit UI |
| `test_eda.py` | pytest suite |
| `make_sample.py` | Generates sample data with planted problems |

## Limitations

IQR flags values that are unusual, not necessarily wrong. Skewed columns (like revenue) will show many "outliers" that are legitimate, so treat flags as prompts to investigate.
