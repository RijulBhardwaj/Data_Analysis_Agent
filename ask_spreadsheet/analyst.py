"""Natural-language questions -> pandas code -> sandbox -> plain-English answer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd

from .llm import LLMClient, LLMError
from .profile import column_kind
from .sandbox import SandboxError, SandboxResult, run_code

SYSTEM = """You are a careful data analyst. The user has a pandas DataFrame named `df`.
Answer their question by writing Python code in ONE ```python block, then nothing else.
Rules:
- Available names: df, pd, np, px (plotly.express), go (plotly.graph_objects). You may also `import pandas/numpy/plotly`.
- No file, network, OS or introspection access; no open(), eval(), getattr(), dunder attributes, df.query().
- Put the answer in a variable `result` (a DataFrame, Series or a single value). Keep tables under ~50 rows.
- If a chart helps, also build a plotly figure in `fig` (e.g. px.bar). Do not call fig.show().
- Do not modify `df` in place in a way the question did not ask for. Use only the columns listed below.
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


@dataclass
class Analysis:
    question: str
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


def ask(df: pd.DataFrame, question: str, llm: LLMClient, history: list[Analysis] | None = None, timeout: float = 15.0) -> Analysis:
    """Run one question. Retries once, feeding back the sandbox error."""
    out = Analysis(question)
    msgs: list[dict] = []
    for h in (history or [])[-3:]:
        if h.code:
            msgs += [{"role": "user", "content": h.question}, {"role": "assistant", "content": f"```python\n{h.code}\n```"}]
    msgs.append({"role": "user", "content": f"{schema_text(df)}\n\nQuestion: {question}"})
    system = SYSTEM
    try:
        for attempt in range(2):
            reply = llm.complete(system, msgs)
            try:
                out.code = extract_code(reply)
                out.result = run_code(out.code, df, timeout=timeout)
                out.error = ""
                break
            except SandboxError as e:
                out.error = str(e)
                out.result = None
                msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"That failed: {e}\nFix the code and reply with one ```python block."}]
        if out.result is not None:
            out.answer = llm.complete(
                ANSWER_SYSTEM,
                [{"role": "user", "content": f"Question: {question}\n\nResult:\n{_preview(out.result)}"}],
                max_tokens=400,
            )
    except LLMError as e:
        out.error = str(e)
    return out


def heuristic_questions(df: pd.DataFrame, n: int = 6) -> list[str]:
    """Key-free suggestions built from the schema."""
    kinds = {c: column_kind(df[c]) for c in df.columns}
    num = [c for c, k in kinds.items() if k == "numeric"]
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
        [{"role": "user", "content": f"{schema_text(df)}\n\nSuggest {n} short questions a business user would ask."}],
        max_tokens=600,
    )
    m = re.search(r"\[.*\]", reply, re.S)
    try:
        qs = [str(q) for q in json.loads(m.group(0))] if m else []
    except json.JSONDecodeError:
        qs = []
    return qs[:n] or heuristic_questions(df, n)
