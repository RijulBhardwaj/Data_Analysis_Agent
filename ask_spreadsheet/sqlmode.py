"""DuckDB SQL mode: the LLM writes one read-only SELECT over the uploaded tables (joins allowed).

Safety layers: (1) the statement must parse as exactly one SELECT (DuckDB's own parser);
(2) the connection is in-memory with external access (files, URLs, COPY, ATTACH, extensions)
disabled and the configuration locked *before* the query runs, so the model cannot re-enable it;
(3) memory/thread caps; (4) a wall-clock timeout that interrupts the query.
"""

from __future__ import annotations

import re
import threading

import duckdb
import pandas as pd

from .profile import column_kind
from .sandbox import SandboxError, SandboxResult

MAX_ROWS = 1000


def safe_table_name(name: str, taken: set[str] | None = None) -> str:
    """File name -> SQL identifier (`sales 2024.csv` -> `sales_2024`), unique within `taken`."""
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", name.strip())
    base = re.sub(r"\W+", "_", stem).strip("_").lower() or "table"
    if base[0].isdigit():
        base = "t_" + base
    out, i = base, 2
    while taken and out in taken:
        out, i = f"{base}_{i}", i + 1
    return out


def _connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register(name, df)
    for stmt in (
        "SET python_enable_replacements=false",
        "SET enable_external_access=false",
        "SET autoload_known_extensions=false",
        "SET autoinstall_known_extensions=false",
        "SET memory_limit='512MB'",
        "SET threads=2",
        "SET lock_configuration=true",  # must be last: nothing above can be changed afterwards
    ):
        con.execute(stmt)
    return con


def check_sql(con: duckdb.DuckDBPyConnection, sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise SandboxError("The model returned no SQL.")
    try:
        stmts = con.extract_statements(sql)
    except Exception as e:
        raise SandboxError(f"SQL syntax error: {str(e)[:300]}") from e
    if len(stmts) != 1:
        raise SandboxError("Exactly one SQL statement is allowed.")
    if stmts[0].type != duckdb.StatementType.SELECT:
        raise SandboxError("Only a single read-only SELECT statement is allowed.")
    return sql


def run_sql(sql: str, tables: dict[str, pd.DataFrame], timeout: float = 15.0) -> SandboxResult:
    con = _connect(tables)
    try:
        sql = check_sql(con, sql)
        timer = threading.Timer(timeout, con.interrupt)
        timer.start()
        try:
            # `sql` was validated as a single SELECT and runs on a locked, file-less, in-memory connection.
            df = con.execute(f"SELECT * FROM ({sql}) AS q LIMIT {MAX_ROWS}").df()  # nosec B608
        except duckdb.InterruptException as e:
            raise SandboxError(f"Query timed out after {timeout:.0f}s and was stopped.") from e
        except Exception as e:
            raise SandboxError(f"{type(e).__name__}: {str(e)[:400]}") from e
        finally:
            timer.cancel()
    finally:
        con.close()
    if df.shape == (1, 1):
        return SandboxResult("scalar", scalar=str(df.iat[0, 0]), table=df)
    return SandboxResult("table", table=df)


def schema_text_multi(tables: dict[str, pd.DataFrame], sample_rows: int = 3) -> str:
    parts = []
    for name, df in tables.items():
        lines = [f"Table `{name}` ({len(df)} rows). Columns (name: dtype, kind, missing):"]
        for c in df.columns:
            lines.append(f'- "{c}": {df[c].dtype}, {column_kind(df[c])}, {int(df[c].isna().sum())} missing')
        lines.append("First rows:\n" + df.head(sample_rows).to_csv(index=False))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)
