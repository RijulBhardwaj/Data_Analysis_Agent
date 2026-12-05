"""Bundled SYNTHETIC sample datasets (generated with a fixed seed; not real data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLES = {
    "Synthetic sales (clean)": "sample_sales_synthetic.csv",
    "Synthetic customers (messy, for cleaning)": "sample_customers_messy_synthetic.csv",
}


def make_sales(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "East", "West"]
    cats = {"Laptops": (900, 250), "Phones": (600, 180), "Accessories": (40, 15), "Monitors": (280, 70)}
    reps = ["Avery", "Blake", "Casey", "Drew", "Emery", "Finley"]
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    cat = rng.choice(list(cats), n, p=[0.2, 0.25, 0.4, 0.15])
    price = np.array([max(5.0, rng.normal(*cats[c])) for c in cat]).round(2)
    qty = rng.integers(1, 6, n)
    disc = rng.choice([0, 0, 0, 0.05, 0.1, 0.2], n)
    df = pd.DataFrame(
        {
            "order_id": np.arange(10000, 10000 + n),
            "order_date": dates.normalize(),
            "region": rng.choice(regions, n, p=[0.3, 0.25, 0.25, 0.2]),
            "sales_rep": rng.choice(reps, n),
            "category": cat,
            "unit_price": price,
            "quantity": qty,
            "discount": disc,
        }
    )
    df["revenue"] = (df.unit_price * df.quantity * (1 - df.discount)).round(2)
    return df.sort_values("order_date").reset_index(drop=True)


def make_messy_customers(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "name": [f"Customer {i}" for i in range(1, n + 1)],
            "signup_date": (
                pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
            ).strftime("%Y-%m-%d"),
            "age": rng.integers(18, 80, n).astype(float),
            "plan": rng.choice(["Free", "Pro", "Team"], n, p=[0.5, 0.3, 0.2]),
            "monthly_spend": [f"${v:,.2f}" for v in rng.gamma(2, 30, n)],
            "is_active": rng.choice(["yes", "no"], n),
        }
    )
    df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "plan"] = None
    df.loc[rng.choice(n, 15, replace=False), "name"] = df["name"] + "  "
    return pd.concat([df, df.sample(12, random_state=1)], ignore_index=True)


REPS_FILE = "sample_reps_synthetic.csv"
JOIN_DEMO = "Synthetic sales + reps (multi-table join demo)"


def make_reps() -> pd.DataFrame:
    """Lookup table keyed by `sales_rep`, for the multi-table join demo (synthetic)."""
    return pd.DataFrame(
        {
            "sales_rep": ["Avery", "Blake", "Casey", "Drew", "Emery", "Finley"],
            "team": ["Enterprise", "Enterprise", "SMB", "SMB", "Retail", "Retail"],
            "annual_quota": [300000, 320000, 250000, 250000, 200000, 180000],
        }
    )


def load_tables(label: str) -> dict[str, pd.DataFrame]:
    """name -> DataFrame for a sample choice (the join demo returns two tables)."""
    if label == JOIN_DEMO:
        return {"sales": load_sample("Synthetic sales (clean)"), "reps": pd.read_csv(DATA_DIR / REPS_FILE)}
    return {"data": load_sample(label)}


def load_sample(label: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / SAMPLES[label])
    if "order_date" in df:
        df["order_date"] = pd.to_datetime(df["order_date"])
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    make_sales().to_csv(DATA_DIR / SAMPLES["Synthetic sales (clean)"], index=False)
    make_reps().to_csv(DATA_DIR / REPS_FILE, index=False)
    make_messy_customers().to_csv(
        DATA_DIR / SAMPLES["Synthetic customers (messy, for cleaning)"], index=False
    )
