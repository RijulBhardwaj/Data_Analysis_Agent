"""Ask Your Spreadsheet - Streamlit entry point (thin UI over the ask_spreadsheet package)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ask_spreadsheet import analyst, charts, cleaning, io as sio, profile as prof, samples
from ask_spreadsheet.llm import PROVIDERS, LLMClient, LLMError

st.set_page_config(page_title="Ask Your Spreadsheet", page_icon="📊", layout="wide")
st.title("📊 Ask Your Spreadsheet")
st.caption("Profile, chart and clean a CSV/Excel file without a key. Add an API key to ask questions in plain English.")

# ---------------- sidebar: LLM settings ----------------
with st.sidebar:
    st.header("AI settings (optional)")
    provider = st.selectbox("Provider", list(PROVIDERS), help="Only needed for the Ask tab.")
    secret_name = f"{provider.upper()}_API_KEY"
    try:
        secret_default = st.secrets.get(secret_name, "")
    except Exception:
        secret_default = ""
    api_key = st.text_input(f"{provider} API key", type="password", value=secret_default,
                            help="Used only for this session; never stored or logged.")
    model = st.selectbox("Model", PROVIDERS[provider]["models"])
    st.caption("When you ask a question, the column names, the first 3 rows and the result preview are sent to the provider.")


def get_llm() -> LLMClient | None:
    if not api_key:
        return None
    return LLMClient(provider, api_key, model)


# ---------------- data source ----------------
def set_data(df: pd.DataFrame, name: str) -> None:
    st.session_state.update(df=df, original=df.copy(), source=name, chat=[], suggestions=None)


src = st.radio("Data", ["Sample dataset", "Upload a file"], horizontal=True)
if src == "Sample dataset":
    label = st.selectbox("Sample", list(samples.SAMPLES), help="Both datasets are synthetic (generated, not real).")
    if st.session_state.get("source") != label:
        set_data(samples.load_sample(label), label)
else:
    up = st.file_uploader("CSV, TSV or Excel file", type=["csv", "tsv", "txt", "xlsx", "xlsm"])
    if up is not None:
        raw = up.getvalue()
        sheet = 0
        if up.name.lower().endswith((".xlsx", ".xlsm")):
            try:
                sheets = sio.excel_sheets(raw)
                sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else sheets[0]
            except Exception as e:
                st.error(f"Could not open workbook: {e}")
                st.stop()
        key = f"{up.name}:{len(raw)}:{sheet}"
        if st.session_state.get("source") != key:
            try:
                set_data(sio.load_table(up.name, raw, sheet), key)
            except ValueError as e:
                st.error(str(e))
                st.stop()

if "df" not in st.session_state or (src == "Upload a file" and up is None):
    st.info("Pick a sample dataset or upload a file to begin.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
st.write(f"**{len(df):,} rows x {df.shape[1]} columns**")

tab_profile, tab_charts, tab_clean, tab_ask = st.tabs(["Profile", "Charts", "Clean", "Ask"])

# ---------------- profile ----------------
with tab_profile:
    p = prof.profile(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{p['rows']:,}")
    c2.metric("Columns", p["cols"])
    c3.metric("Duplicate rows", p["duplicate_rows"])
    c4.metric("Missing cells", p["missing_cells"])
    st.subheader("Schema and missing values")
    st.dataframe(p["columns"], hide_index=True, width="stretch")
    if not p["numeric_summary"].empty:
        st.subheader("Numeric summary")
        st.dataframe(p["numeric_summary"], width="stretch")
    if not p["correlations"].empty:
        st.subheader("Correlations")
        st.plotly_chart(charts.correlation_heatmap(p["correlations"]), width="stretch")
        strong = prof.strong_correlations(p["correlations"])
        if strong:
            st.write("Strong pairs (|r| >= 0.5): " + ", ".join(f"{a}~{b} ({v})" for a, b, v in strong))
    if p["top_categories"]:
        st.subheader("Top categories")
        cols = st.columns(2)
        for i, (c, t) in enumerate(p["top_categories"].items()):
            cols[i % 2].write(f"**{c}**")
            cols[i % 2].dataframe(t, hide_index=True, width="stretch")
    with st.expander("Preview data"):
        st.dataframe(df.head(100), width="stretch")

# ---------------- charts ----------------
with tab_charts:
    cols = list(df.columns)
    a, b, c, d, e = st.columns(5)
    kind = a.selectbox("Chart type", charts.CHART_TYPES)
    kinds = {col: prof.column_kind(df[col]) for col in cols}
    x_pref = [col for col in cols if kinds[col] in ("categorical", "datetime")] or cols
    num_pref = [col for col in cols if kinds[col] == "numeric" and df[col].nunique() < len(df)] or [col for col in cols if kinds[col] == "numeric"]
    x = b.selectbox("X", cols, index=cols.index(x_pref[0]) if kind not in ("histogram", "box") else cols.index(num_pref[0] if num_pref else cols[0]))
    y_opts = [None] + cols
    y = c.selectbox("Y", y_opts, index=0 if kind in ("histogram", "box", "pie") or not num_pref else y_opts.index(num_pref[-1]))
    color = d.selectbox("Color / group", [None] + cols)
    agg = e.selectbox("Aggregate (bar/line)", charts.AGGS)
    try:
        st.plotly_chart(charts.make_chart(df, kind, x, y, color, agg), width="stretch")
    except Exception as ex:
        st.warning(f"Cannot draw this chart: {ex}")

# ---------------- clean ----------------
with tab_clean:
    st.write("Choose steps, review the log, then apply. Cleaning changes the working copy used by every tab.")
    do_dupes = st.checkbox("Drop duplicate rows")
    do_types = st.checkbox("Fix data types (strip spaces, text to numbers/dates/booleans)")
    with st.expander("Fill missing values", expanded=df.isna().any().any()):
        plan = {}
        for col in df.columns[df.isna().any()]:
            r1, r2 = st.columns([2, 1])
            strat = r1.selectbox(f"{col} ({int(df[col].isna().sum())} missing)", cleaning.FILL_STRATEGIES, key=f"fill_{col}")
            const = r2.text_input("Value", key=f"const_{col}") if strat == "constant" else None
            plan[col] = (strat, const)
        if not plan:
            st.write("No missing values.")
    cc1, cc2 = st.columns(2)
    if cc1.button("Apply cleaning", type="primary"):
        work, log = df, []
        if do_types:
            work, l = cleaning.fix_dtypes(work); log += l
        if do_dupes:
            work, l = cleaning.drop_duplicates(work); log += l
        work, l = cleaning.fill_missing(work, plan); log += l
        st.session_state["df"] = work
        st.session_state["clean_log"] = log or ["Nothing to change."]
        st.rerun()
    if cc2.button("Reset to original"):
        st.session_state["df"] = st.session_state["original"].copy()
        st.session_state["clean_log"] = ["Reset to the original data."]
        st.rerun()
    for line in st.session_state.get("clean_log", []):
        st.write("- " + line)
    d1, d2 = st.columns(2)
    d1.download_button("Download cleaned CSV", sio.to_csv_bytes(df), "cleaned.csv", "text/csv")
    d2.download_button("Download cleaned Excel", sio.to_xlsx_bytes(df), "cleaned.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---------------- ask ----------------
def render_analysis(a: analyst.Analysis) -> None:
    if a.error and a.result is None:
        st.error(a.error)
    if a.answer:
        st.write(a.answer)
    if a.code:
        with st.expander("Code that was run"):
            st.code(a.code, language="python")
    if a.result is not None:
        if a.result.table is not None:
            st.dataframe(a.result.table, hide_index=True, width="stretch")
        elif a.result.scalar is not None:
            st.metric("Result", a.result.scalar)
        if a.result.fig is not None:
            st.plotly_chart(a.result.fig, width="stretch")


with tab_ask:
    llm = get_llm()
    if llm is None:
        st.info(f"Add a {provider} API key in the sidebar to ask questions. Profile, Charts and Clean work without one.")
    st.subheader("Suggested questions")
    if llm is not None and st.button("Generate with AI"):
        try:
            st.session_state["suggestions"] = analyst.suggest_questions(df, llm)
        except LLMError as e:
            st.error(str(e))
    suggestions = st.session_state.get("suggestions") or analyst.heuristic_questions(df)
    picked = None
    for i, q in enumerate(suggestions):
        if st.button(q, key=f"sug_{i}", disabled=llm is None):
            picked = q
    for turn in st.session_state.get("chat", []):
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            render_analysis(turn)
    typed = st.chat_input("Ask a question about your data", disabled=llm is None)
    question = typed or picked
    if question and llm is not None:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                res = analyst.ask(df, question, llm, st.session_state.get("chat", []))
            render_analysis(res)
        st.session_state.setdefault("chat", []).append(res)
