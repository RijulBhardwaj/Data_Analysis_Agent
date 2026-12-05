from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def run():
    at = AppTest.from_file(ROOT, default_timeout=60).run()
    assert not at.exception
    return at


def test_boots_with_sample_and_all_tabs():
    at = run()
    assert len(at.tabs) == 4
    assert any("rows x" in m.value for m in at.markdown)


def test_switch_sample_and_clean_flow():
    at = run()
    next(s for s in at.selectbox if s.label == "Sample").select(
        "Synthetic customers (messy, for cleaning)"
    ).run()
    assert not at.exception
    labels = [c.label for c in at.checkbox]
    at.checkbox[labels.index("Drop duplicate rows")].check()
    at.checkbox[labels.index("Fix data types (strip spaces, text to numbers/dates/booleans)")].check()
    next(b for b in at.button if b.label == "Apply cleaning").click().run()
    assert not at.exception
    assert any("duplicate" in m.value for m in at.markdown)
    assert at.session_state["df"].duplicated().sum() == 0


def test_ask_tab_without_key_degrades():
    at = run()
    assert any("API key" in i.value for i in at.info)
    assert all(b.disabled for b in at.button if b.key and b.key.startswith("sug_"))


def test_ask_flow_with_mocked_llm(monkeypatch):
    from ask_spreadsheet.llm import LLMClient

    replies = iter(
        ["```python\nresult = df.groupby('region', as_index=False)['revenue'].sum()\n```", "North leads."]
    )
    monkeypatch.setattr(LLMClient, "complete", lambda self, *a, **k: next(replies))
    at = run()
    next(t for t in at.text_input if "API key" in t.label).set_value("sk-test").run()
    at.chat_input[0].set_value("revenue by region").run()
    assert not at.exception
    assert any("North leads." in m.value for m in at.markdown)
    assert len(at.session_state["chat"]) == 1 and not at.session_state["chat"][0].error


def test_join_demo_sql_mode_with_mocked_llm(monkeypatch):
    from ask_spreadsheet.llm import LLMClient

    replies = iter(
        [
            "```sql\nSELECT r.team, SUM(s.revenue) AS t FROM sales s JOIN reps r USING (sales_rep) GROUP BY 1 ORDER BY 2 DESC\n```",
            "Enterprise leads.",
        ]
    )
    monkeypatch.setattr(LLMClient, "complete", lambda self, *a, **k: next(replies))
    at = run()
    next(s for s in at.selectbox if s.label == "Sample").select(
        "Synthetic sales + reps (multi-table join demo)"
    ).run()
    assert not at.exception
    assert any("Tables available" in c.value for c in at.caption)
    next(t for t in at.text_input if "API key" in t.label).set_value("sk-test").run()
    next(r for r in at.radio if r.key == "mode").set_value(
        "SQL (DuckDB, read-only, joins across tables)"
    ).run()
    at.chat_input[0].set_value("revenue by team").run()
    assert not at.exception
    chat = at.session_state["chat"]
    assert chat[0].mode == "sql" and chat[0].result.table.iloc[0, 0] == "Enterprise"
    assert any("Export notebook" in str(b.label) for b in at.get("download_button"))
