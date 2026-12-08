"""Loading uploads and exporting cleaned data."""

from __future__ import annotations

import io

import pandas as pd

MAX_ROWS = 500_000


def excel_sheets(data: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


def load_table(name: str, data: bytes, sheet: str | int = 0) -> pd.DataFrame:
    """Read a CSV/TSV/XLSX upload into a DataFrame. Raises ValueError with a readable message."""
    lower = name.lower()
    try:
        if lower.endswith((".xlsx", ".xlsm", ".xls")):
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet)
        elif lower.endswith((".csv", ".tsv", ".txt")):
            df = None
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise ValueError("Could not decode the file as text.")
        else:
            raise ValueError("Unsupported file type. Upload a .csv, .tsv or .xlsx file.")
    except ValueError:
        raise
    except Exception as e:  # parser errors, empty files, corrupt xlsx
        raise ValueError(f"Could not read '{name}': {e}") from e
    if df.empty or df.shape[1] == 0:
        raise ValueError("The file has no rows or no columns.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"File has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="cleaned")
    return buf.getvalue()
