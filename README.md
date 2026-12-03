<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon panda holding a small bar-chart board in front of its belly."></td>
<td>
<h1>Chat with your CSV</h1>
<b>Ask questions of any CSV in plain English.</b><br>
<b>Get back an answer, a table or a chart.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.10+">
<img src="https://img.shields.io/badge/AGENT-LANGCHAIN_PANDAS-1C3C3C?style=for-the-badge&labelColor=0D1117" alt="AGENT: LANGCHAIN PANDAS">
<img src="https://img.shields.io/badge/OUTPUT-TEXT_%2F_TABLE_%2F_CHART-F59E0B?style=for-the-badge&labelColor=0D1117" alt="OUTPUT: TEXT / TABLE / CHART">
<img src="https://img.shields.io/badge/STACK-STREAMLIT_%2B_OPENAI-FF4B4B?style=for-the-badge&labelColor=0D1117" alt="STACK: STREAMLIT + OPENAI">
</p>
<p align="center">
<img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat" alt="LangChain">
<img src="https://img.shields.io/badge/OpenAI-412991?style=flat&logo=openai&logoColor=white" alt="OpenAI">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/python--dotenv-475569?style=flat" alt="python-dotenv">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=streamlit+run+interface.py" alt="Animated terminal line typing: streamlit run interface.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a panda has a CSV but does not write pandas, a LangChain agent writes the code, and the Streamlit app returns an answer, table or chart.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Chat with your CSV: upload a CSV, a LangChain pandas agent writes code, replies in JSON, Streamlit shows an answer, table, bar chart or line chart." width="900">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish, logo, bring-your-own API key and fixed requirements (PR #1).
- **2024-09-14**: README refinements.
- **2024-09-13**: Repository created; LangChain agent and Streamlit interface added.


## Features

- Upload any CSV and ask questions in natural language
- The LLM writes and runs pandas code over your data (LangChain `create_pandas_dataframe_agent`)
- Replies are constrained to JSON so the UI can render a text answer, a table, a bar chart or a line chart
- Bring your own OpenAI key in the sidebar, or set it in `.env`

## Architecture

```mermaid
flowchart LR
  U[User + CSV upload] --> S[Streamlit interface.py]
  S --> A[agent.py: pandas DataFrame agent]
  A --> L[OpenAI LLM]
  L -->|generated pandas code| A
  A -->|JSON: answer / table / bar / line| S
  S --> R[st.write / st.table / st.bar_chart / st.line_chart]
```

## Tech stack

Python, LangChain (`langchain-experimental`, `langchain-community`), OpenAI, Streamlit, pandas, django-environ.

## Quickstart

```bash
git clone https://github.com/RijulBhardwaj/Data_Analysis_Agent.git
cd Data_Analysis_Agent/LangChain_Data_Analysis_Agent
pip install -r requirements.txt
cp .env.example .env            # put your key in .env, or paste it in the app sidebar
streamlit run interface.py
```

Security note: the agent is created with `allow_dangerous_code=True`, so model-generated Python runs on the machine hosting the app. Only run it locally or in a sandbox, and do not expose it publicly with a shared key.

## Project structure

```
LangChain_Data_Analysis_Agent/
  agent.py          # builds the agent, wraps the query in a JSON-output prompt
  interface.py      # Streamlit UI: upload, query, render answer/table/chart
  requirements.txt
  .env.example
```

## Results

This is a tooling demo; no accuracy benchmark has been run, and none is claimed.

## Roadmap

- Move to a chat-style model (`ChatOpenAI`) and the current LangChain agent API
- Sandbox code execution
- Handle non-JSON model replies gracefully
- Sample dataset and screenshot in the README

See also [Data_Analysis_Agent_2](https://github.com/RijulBhardwaj/Data_Analysis_Agent_2), the AutoGen / OpenAI Assistants variant.
