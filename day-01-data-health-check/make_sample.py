"""Generate a messy synthetic sales export to test the app with."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "sample_data" / "sales_export.csv"

rng = np.random.default_rng(42)
n = 500

df = pd.DataFrame({
    "order_id": np.arange(10001, 10001 + n),
    "order_date": pd.date_range("2026-01-01", periods=n, freq="17h").strftime("%Y-%m-%d"),
    "region": rng.choice(["East", "West", "South", "North"], n),
    "product": rng.choice(["Blender", "Toaster", "Kettle", "Air Fryer"], n),
    "units": rng.integers(1, 40, n),
    "unit_price": rng.choice([19.99, 24.99, 49.99, 89.99], n),
    "discount_pct": rng.uniform(0, 0.3, n).round(2),
})
df["revenue"] = (df["units"] * df["unit_price"] * (1 - df["discount_pct"])).round(2)

# Plant real-world problems
df.loc[rng.choice(n, 25, replace=False), "region"] = np.nan          # missing values
df.loc[rng.choice(n, 10, replace=False), "discount_pct"] = np.nan
df.loc[rng.choice(n, 5, replace=False), "units"] = 900               # outliers / typos
df = pd.concat([df, df.sample(8, random_state=1)], ignore_index=True)  # duplicate rows

OUT.parent.mkdir(exist_ok=True)
df.to_csv(OUT, index=False)
print(f"Wrote {OUT.relative_to(Path(__file__).parent)} with {len(df)} rows")
