"""Small, transparent data-cleaning helpers. Each returns (new_df, log_lines)."""

from __future__ import annotations

import pandas as pd
from pandas.api import types as pt

FILL_STRATEGIES = ("none", "mean", "median", "mode", "constant", "forward fill", "drop rows")


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    n = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), [f"Dropped {n} duplicate row(s)."]


def fill_missing(df: pd.DataFrame, plan: dict[str, tuple[str, object]]) -> tuple[pd.DataFrame, list[str]]:
    """plan: column -> (strategy, constant). Strategies in FILL_STRATEGIES."""
    out = df.copy()
    log: list[str] = []
    for col, (strategy, const) in plan.items():
        if col not in out or strategy == "none":
            continue
        miss = int(out[col].isna().sum())
        if miss == 0:
            continue
        s = out[col]
        if strategy == "drop rows":
            out = out[out[col].notna()]
        elif strategy in ("mean", "median"):
            if not pt.is_numeric_dtype(s):
                log.append(f"{col}: {strategy} needs a numeric column; skipped.")
                continue
            out[col] = s.fillna(s.mean() if strategy == "mean" else s.median())
        elif strategy == "mode":
            m = s.mode(dropna=True)
            if m.empty:
                continue
            out[col] = s.fillna(m.iloc[0])
        elif strategy == "forward fill":
            out[col] = s.ffill()
        elif strategy == "constant":
            val = const
            if pt.is_numeric_dtype(s):
                try:
                    val = float(const)
                except (TypeError, ValueError):
                    log.append(f"{col}: constant '{const}' is not numeric; skipped.")
                    continue
            out[col] = s.fillna(val)
        log.append(f"{col}: handled {miss} missing value(s) with '{strategy}'.")
    return out.reset_index(drop=True), log


_BOOL = {"true": True, "false": False, "yes": True, "no": False}


def fix_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Strip whitespace; convert text columns to numeric / datetime / boolean when >=90% parse."""
    out = df.copy()
    log: list[str] = []
    for c in out.columns:
        s = out[c]
        if not (pt.is_object_dtype(s) or pt.is_string_dtype(s)):
            continue
        stripped = s.astype("string").str.strip()
        nn = stripped.notna() & (stripped != "")
        if not nn.any():
            continue
        if (stripped[nn].str.lower().isin(_BOOL)).all():
            out[c] = stripped.str.lower().map(_BOOL).astype("boolean")
            log.append(f"{c}: converted to boolean.")
            continue
        cleaned = stripped.str.replace(r"[\$€£,\s]", "", regex=True).str.replace(r"%$", "", regex=True)
        num = pd.to_numeric(cleaned, errors="coerce")
        if num[nn].notna().mean() >= 0.9:
            out[c] = num
            log.append(f"{c}: converted to numeric ({int(num[nn].isna().sum())} unparseable -> missing).")
            continue
        if stripped[nn].str.contains(r"[-/]|\d{4}", regex=True).mean() >= 0.9:
            dt = pd.to_datetime(stripped, errors="coerce", format="mixed")
            if dt[nn].notna().mean() >= 0.9:
                out[c] = dt
                log.append(f"{c}: converted to datetime ({int(dt[nn].isna().sum())} unparseable -> missing).")
                continue
        if not stripped.equals(s.astype("string")):
            out[c] = stripped.astype(object).where(nn, None)
            log.append(f"{c}: stripped whitespace.")
    return out, log
