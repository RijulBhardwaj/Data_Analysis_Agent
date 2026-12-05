"""Eval harness: 15 questions with known answers over the synthetic sales + reps sample.

`ScriptedLLM` replies with each question's reference SQL, so a mocked run proves the harness and the
SQL execution path end to end (it does NOT measure model accuracy). `evals/run_eval.py --real` runs
the same questions against a real provider and reports accuracy.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import samples
from .analyst import ANSWER_SYSTEM, Analysis, ask_sql

QUESTIONS_FILE = Path(__file__).resolve().parent.parent / "evals" / "questions.json"


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(Path(path).read_text())


class ScriptedLLM:
    """Duck-typed LLMClient: answers each question with its reference SQL."""

    provider, model = "mock", "reference-sql"

    def __init__(self, questions: list[dict]):
        self.by_question = {q["question"]: q["ref_sql"] for q in questions}

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str:
        if system == ANSWER_SYSTEM:
            return "Reference answer."
        text = messages[-1]["content"]
        question = text.rsplit("Question: ", 1)[-1]
        return f"```sql\n{self.by_question[question]}\n```"


def _cells(df: pd.DataFrame) -> list:
    return [v for v in df.iloc[0].tolist()] if df is not None and len(df) else []


def check_answer(analysis: Analysis, expect: dict) -> bool:
    """Number: any cell of the first result row within 0.5% (or 0.01). Text: any first-row cell equals it."""
    res = analysis.result
    if res is None or res.table is None:
        return False
    cells = _cells(res.table)
    if expect["type"] == "number":
        want = float(expect["value"])
        for v in cells:
            try:
                if math.isclose(float(v), want, rel_tol=5e-3, abs_tol=0.01):
                    return True
            except (TypeError, ValueError):
                continue
        return False
    return any(str(v).strip().lower() == str(expect["value"]).lower() for v in cells)


@dataclass
class EvalReport:
    total: int = 0
    correct: int = 0
    rows: list[dict] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def run_eval(
    llm, questions: list[dict] | None = None, tables: dict[str, pd.DataFrame] | None = None
) -> EvalReport:
    questions = questions or load_questions()
    tables = tables or samples.load_tables(samples.JOIN_DEMO)
    rep = EvalReport()
    for q in questions:
        a = ask_sql(tables, q["question"], llm)
        ok = check_answer(a, q["expect"])
        rep.total += 1
        rep.correct += ok
        rep.rows.append({"id": q["id"], "ok": ok, "question": q["question"], "sql": a.code, "error": a.error})
    return rep
