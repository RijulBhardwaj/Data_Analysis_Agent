<div align="center">

<img src="assets/logo.svg" alt="Chat with your CSV logo" width="120" />

# Chat with your CSV

**A Streamlit app that lets you ask questions of any CSV in plain English and get back an answer, table or chart, powered by a LangChain pandas agent.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-pandas%20agent-1C3C3C)
![OpenAI](https://img.shields.io/badge/OpenAI-LLM-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Chat with your CSV: upload a CSV, a LangChain pandas agent writes code, replies in JSON, Streamlit shows an answer, table, bar chart or line chart." width="900">

</div>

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
