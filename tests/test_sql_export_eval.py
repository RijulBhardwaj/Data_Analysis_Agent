import json

import pandas as pd
import pytest

from ask_spreadsheet import analyst, export, samples
from ask_spreadsheet.evals import ScriptedLLM, load_questions, run_eval
from ask_spreadsheet.sandbox import SandboxError
from ask_spreadsheet.sqlmode import run_sql, safe_table_name

T = {
    "a": pd.DataFrame({"k": [1, 2, 3], "v": [10, 20, 30]}),
    "b": pd.DataFrame({"k": [1, 2], "w": ["x", "y"]}),
}


def test_safe_table_name():
    assert safe_table_name("Sales 2024.csv") == "sales_2024"
    assert safe_table_name("2024.csv") == "t_2024"
    assert safe_table_name("a.csv", {"a"}) == "a_2"


def test_join_and_scalar():
    r = run_sql("SELECT a.k, w, v FROM a JOIN b USING (k) ORDER BY k", T)
    assert r.table["v"].tolist() == [10, 20]
    assert run_sql("SELECT SUM(v) FROM a", T).scalar == "60.0"


@pytest.mark.parametrize(
    "sql",
    [
        "DROP VIEW a",
        "DELETE FROM a",
        "CREATE TABLE z AS SELECT 1",
        "COPY a TO '/tmp/x.csv'",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT 1; SELECT 2",
        "SET enable_external_access=true",
        "ATTACH '/tmp/x.db'",
        "INSTALL httpfs",
        "PRAGMA database_list",
        "SELECT * FROM df",
        "",
    ],
)
def test_sql_rejected(sql):
    with pytest.raises(SandboxError):
        run_sql(sql, T)


def test_sql_cannot_mutate_source():
    with pytest.raises(SandboxError):
        run_sql("UPDATE a SET v = 0", T)
    assert T["a"]["v"].tolist() == [10, 20, 30]


def test_sql_timeout():
    with pytest.raises(SandboxError, match="timed out"):
        run_sql("SELECT COUNT(*) FROM range(100000000000) r1, range(100000000000) r2", T, timeout=0.5)


def test_ask_sql_retry_and_history():
    replies = iter(
        ["```sql\nSELECT nope FROM a\n```", "```sql\nSELECT SUM(v) AS s FROM a\n```", "Total is 60."]
    )
    seen = []

    class L:
        def complete(self, system, messages, max_tokens=1500):
            seen.append(messages)
            return next(replies)

    out = analyst.ask_sql(T, "total v?", L())
    assert out.mode == "sql" and out.error == "" and out.result.scalar == "60.0" and "60" in out.answer
    assert "That failed" in seen[1][-1]["content"]


def test_eval_has_15_and_mock_passes():
    qs = load_questions()
    assert len(qs) == 15
    rep = run_eval(ScriptedLLM(qs))
    assert rep.correct == 15, [r for r in rep.rows if not r["ok"]]


def test_eval_detects_wrong_answer():
    qs = load_questions()[:2]
    wrong = ScriptedLLM(qs)
    wrong.by_question[qs[0]["question"]] = "SELECT 1"
    rep = run_eval(wrong, qs)
    assert [r["ok"] for r in rep.rows] == [False, True]


def test_export_markdown_and_notebook():
    qs = load_questions()[:1]
    a = analyst.ask_sql(samples.load_tables(samples.JOIN_DEMO), qs[0]["question"], ScriptedLLM(qs))
    md = export.to_markdown([a], "demo")
    assert "```sql" in md and qs[0]["question"] in md and "1500" in md
    nb = json.loads(export.to_notebook([a], samples.load_tables(samples.JOIN_DEMO)))
    assert nb["nbformat"] == 4 and any("duckdb.sql" in "".join(c["source"]) for c in nb["cells"])
    compile("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), "nb", "exec")
