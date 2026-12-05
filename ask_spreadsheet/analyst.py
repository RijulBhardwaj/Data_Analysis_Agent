"""Natural-language questions -> pandas code -> sandbox -> plain-English answer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd

from .llm import LLMClient, LLMError
from .profile import column_kind
from .sandbox import SandboxError, SandboxResult, run_code
from .sqlmode import run_sql, schema_text_multi

SYSTEM = """You are a careful data analyst. The user has a pandas DataFrame named `df`.
Answer their question by writing Python code in ONE ```python block, then nothing else.
Rules:
- Available names: df, pd, np, px (plotly.express), go (plotly.graph_objects). You may also `import pandas/numpy/plotly`.
- No file, network, OS or introspection access; no open(), eval(), getattr(), dunder attributes, df.query().
- Put the answer in a variable `result` (a DataFrame, Series or a single value). Keep tables under ~50 rows.
- If a chart helps, also build a plotly figure in `fig` (e.g. px.bar). Do not call fig.show().
- Do not modify `df` in place in a way the question did not ask for. Use only the columns listed below.
"""

SQL_SYSTEM = """You are a careful data analyst. The user has one or more tables registered in DuckDB (listed below).
Answer their question with ONE read-only DuckDB SQL SELECT statement in a single ```sql block, then nothing else.
Rules:
- Only SELECT (WITH/CTEs and JOINs are fine). No DDL/DML, no file or URL access, no PRAGMA/SET/COPY/ATTACH.
- Use only the tables and columns listed; double-quote column names that contain spaces or capitals.
- Join tables on matching key columns when the question needs more than one table.
- Keep the result under ~50 rows and ORDER BY something meaningful. Round money/ratios sensibly.
"""

ANSWER_SYSTEM = (
    "You explain data results to a non-technical reader in 1-4 plain sentences. "
    "Use only the numbers in the provided result; do not invent figures. If the result looks empty or wrong, say so."
)


def schema_text(df: pd.DataFrame, sample_rows: int = 3) -> str:
    lines = [f"Rows: {len(df)}", "Columns (name: dtype, kind, missing):"]
    for c in df.columns:
        lines.append(f"- {c}: {df[c].dtype}, {column_kind(df[c])}, {int(df[c].isna().sum())} missing")
    lines.append("First rows:\n" + df.head(sample_rows).to_csv(index=False))
    return "\n".join(lines)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = (m.group(1) if m else text).strip()
    if not code:
        raise SandboxError("The model returned no code.")
    return code


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*\n(.*?)```", text, re.S)
    sql = (m.group(1) if m else text).strip()
    if not sql:
        raise SandboxError("The model returned no SQL.")
    return sql


@dataclass
class Analysis:
    question: str
    mode: str = "python"
    code: str = ""
    result: SandboxResult | None = None
    answer: str = ""
    error: str = ""


def _preview(res: SandboxResult) -> str:
    parts = []
    if res.table is not None:
        parts.append(res.table.head(20).to_csv(index=False))
    if res.scalar is not None:
        parts.append(res.scalar)
    if res.fig is not None and not parts:
        parts.append("(a chart was produced; no table)")
    return "\n".join(parts) or "(empty result)"


def ask(
    df: pd.DataFrame,
    question: str,
    llm: LLMClient,
    history: list[Analysis] | None = None,
    timeout: float = 15.0,
) -> Analysis:
    """Python mode: one question over `df`. Retries once, feeding back the sandbox error."""
    return _ask(
        question,
        llm,
        history,
        timeout,
        "python",
        SYSTEM,
        schema_text(df),
        extract_code,
        lambda code: run_code(code, df, timeout=timeout),
    )


def ask_sql(
    tables: dict[str, pd.DataFrame],
    question: str,
    llm: LLMClient,
    history: list[Analysis] | None = None,
    timeout: float = 15.0,
) -> Analysis:
    """SQL mode: the model writes one DuckDB SELECT over all tables (joins allowed)."""
    return _ask(
        question,
        llm,
        history,
        timeout,
        "sql",
        SQL_SYSTEM,
        schema_text_multi(tables),
        extract_sql,
        lambda sql: run_sql(sql, tables, timeout=timeout),
    )


def _ask(question, llm, history, timeout, mode, system, schema, extract, run) -> Analysis:
    out = Analysis(question, mode)
    fence = "python" if mode == "python" else "sql"
    msgs: list[dict] = []
    for h in [x for x in (history or []) if x.mode == mode][-3:]:
        if h.code:
            msgs += [
                {"role": "user", "content": h.question},
                {"role": "assistant", "content": f"```{fence}\n{h.code}\n```"},
            ]
    msgs.append({"role": "user", "content": f"{schema}\n\nQuestion: {question}"})
    try:
        for _ in range(2):
            reply = llm.complete(system, msgs)
            try:
                out.code = extract(reply)
                out.result = run(out.code)
                out.error = ""
                break
            except SandboxError as e:
                out.error = str(e)
                out.result = None
                msgs += [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"That failed: {e}\nFix the code and reply with one ```{fence} block.",
                    },
                ]
        if out.result is not None:
            out.answer = llm.complete(
                ANSWER_SYSTEM,
                [{"role": "user", "content": f"Question: {question}\n\nResult:\n{_preview(out.result)}"}],
                max_tokens=400,
            )
    except LLMError as e:
        out.error = str(e)
    return out


def is_id_like(s: pd.Series) -> bool:
    """Identifier columns (name ends in id, or all-unique integers) are dimensions, not measures."""
    name = str(s.name).strip().lower().replace(" ", "_")
    if (
        name == "id"
        or name.endswith("_id")
        or name.endswith("id")
        and len(name) > 2
        and not name[-3].isalpha()
    ):
        return True
    return bool(pd.api.types.is_integer_dtype(s) and len(s) > 1 and s.nunique() == len(s))


def heuristic_questions(df: pd.DataFrame, n: int = 6) -> list[str]:
    """Key-free suggestions built from the schema."""
    kinds = {c: column_kind(df[c]) for c in df.columns}
    num = [c for c, k in kinds.items() if k == "numeric" and not is_id_like(df[c])]
    cat = [c for c, k in kinds.items() if k == "categorical"]
    dt = [c for c, k in kinds.items() if k == "datetime"]
    qs = []
    if cat and num:
        qs.append(f"What is the total {num[0]} for each {cat[0]}, highest first?")
        qs.append(f"Which {cat[0]} has the highest average {num[-1]}?")
    if dt and num:
        qs.append(f"How does {num[0]} change month by month?")
    if len(num) >= 2:
        qs.append(f"Is {num[0]} related to {num[1]}? Show a scatter chart.")
    if num:
        qs.append(f"What is the distribution of {num[0]}? Show a histogram.")
    if cat:
        qs.append(f"How many rows are there for each {cat[0]}?")
    qs.append("Are there any outliers or unusual values?")
    return qs[:n]


def suggest_questions(df: pd.DataFrame, llm: LLMClient, n: int = 6) -> list[str]:
    reply = llm.complete(
        "You suggest useful, answerable analysis questions about a dataset. Reply with a JSON array of strings only.",
        [
            {
                "role": "user",
                "content": f"{schema_text(df)}\n\nSuggest {n} short questions a business user would ask.",
            }
        ],
        max_tokens=600,
    )
    m = re.search(r"\[.*\]", reply, re.S)
    try:
        qs = [str(q) for q in json.loads(m.group(0))] if m else []
    except json.JSONDecodeError:
        qs = []
    return qs[:n] or heuristic_questions(df, n)
