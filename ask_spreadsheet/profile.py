"""Automatic dataset profile (no LLM needed)."""

from __future__ import annotations

import pandas as pd
from pandas.api import types as pt


def column_kind(s: pd.Series) -> str:
    if pt.is_bool_dtype(s):
        return "boolean"
    if pt.is_datetime64_any_dtype(s):
        return "datetime"
    if pt.is_numeric_dtype(s):
        return "numeric"
    n = s.nunique(dropna=True)
    if n <= max(20, int(0.05 * len(s))):
        return "categorical"
    return "text"


def profile(df: pd.DataFrame, top_n: int = 5) -> dict:
    kinds = {c: column_kind(df[c]) for c in df.columns}
    rows = []
    for c in df.columns:
        s = df[c]
        nonnull = s.dropna()
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "kind": kinds[c],
                "missing": int(s.isna().sum()),
                "missing_pct": round(100 * s.isna().mean(), 2),
                "unique": int(s.nunique(dropna=True)),
                "example": "" if nonnull.empty else str(nonnull.iloc[0]),
            }
        )
    num_cols = [c for c, k in kinds.items() if k == "numeric"]
    cat_cols = [c for c, k in kinds.items() if k in ("categorical", "boolean")]
    summary = df[num_cols].describe().T if num_cols else pd.DataFrame()
    corr = df[num_cols].corr() if len(num_cols) >= 2 else pd.DataFrame()
    top = {
        c: df[c].value_counts(dropna=True).head(top_n).rename_axis(c).reset_index(name="count")
        for c in cat_cols
    }
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "columns": pd.DataFrame(rows),
        "numeric_summary": summary,
        "correlations": corr,
        "top_categories": top,
    }


def strong_correlations(corr: pd.DataFrame, threshold: float = 0.5) -> list[tuple[str, str, float]]:
    out = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            v = corr.loc[a, b]
            if pd.notna(v) and abs(v) >= threshold:
                out.append((a, b, round(float(v), 3)))
    return sorted(out, key=lambda t: -abs(t[2]))
