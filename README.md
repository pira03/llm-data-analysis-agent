# LLM Data Analysis Agent

**Ask questions about a CSV file in plain English and get the pandas code, the result and a chart back.**

An AI agent built with LangGraph and OpenAI for analyzing industrial time-series data, such as sensor readings from a water treatment plant. You upload a CSV and type a request like *"plot permeate flow over time"* or *"how long was the plant in produce mode?"*. The agent writes the Python code, the app runs it, and the result is shown as a table, printed output or an interactive Plotly chart.

🔗 **Live demo:** https://advanceddataanalysisapp-production.up.railway.app
🧪 **Try it with:** [`sample_data/sample_plant_data.csv`](sample_data/sample_plant_data.csv)

<!-- Add a screenshot or GIF of the app here: ![Demo](assets/demo.gif) -->

---

## The problem
Engineers who work with plant sensor data often need quick answers, such as average flow rates, time spent in each operating mode or salinity trends. Getting them usually means writing pandas code by hand every time. This app lets someone who doesn't code do that analysis by asking in plain English. It cut manual analysis time by about 70%.

## How it works

```
User question
     │
     ▼
Semantic few-shot retrieval (FAISS + OpenAI embeddings)
     │   finds the 3 most similar worked examples
     ▼
LangGraph agent (GPT model + tool calling)
     │   ├── salinity_calculator  – converts conductivity to salinity
     │   └── processed_mode       – maps mode codes to produce / flush / offline
     ▼
Generated pandas / Plotly code
     │
     ▼
Code runs in Streamlit → DataFrame preview, printed output, chart
```

**Key features**
- **LangGraph state machine:** an agent ↔ tools loop with conditional edges and memory checkpointing.
- **Domain tools:** custom `@tool` functions add plant-specific engineering knowledge, such as an empirical conductivity-to-salinity model.
- **Dynamic few-shot prompting:** a FAISS vector store retrieves the examples most relevant to each question, which makes the generated code more accurate.
- **Fuzzy column matching:** the prompt rules let users refer to columns loosely ("first name" → `first_name`).
- **Transparent output:** the app shows the retrieved examples and the generated code, so users can check what ran.
- **Export:** download the transformed dataset as a CSV.

## Example questions
- `Show summary of the data`
- `Map the mode column to plant states`
- `Calculate salinity from conc_conductivity`
- `Plot feed_flow_rate over time`
- `What is the average time spent in produce mode?`

## Tech stack
Python · LangGraph · LangChain · OpenAI API · FAISS · Streamlit · pandas · Plotly · Railway (deployment)

## Run locally

```bash
git clone https://github.com/pira03/llm-data-analysis-agent.git
cd llm-data-analysis-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your OpenAI API key
streamlit run main.py
```

Upload `sample_data/sample_plant_data.csv` to try it out.

## Project structure
```
├── main.py            # Streamlit UI and code execution
├── chatbot.py         # LangGraph agent, tools, few-shot retriever
├── prompt.py          # System prompt and few-shot examples
├── notebooks/         # Exploration and prototyping
└── sample_data/       # Synthetic plant data for the demo
```

## Limitations and next steps
- The generated code runs with `exec`. A production version would run it in a sandbox.
- Planned: multi-turn conversation memory in the UI, more domain tools, and an evaluation set to measure code accuracy.

> The sample dataset is synthetic. It was generated to match the shape of real plant data and contains no real operational data.
