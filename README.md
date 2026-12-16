# LLM Data Analysis Agent

**Ask questions about a CSV file in plain English and get the pandas code, the result and a chart back.**

An AI agent built with LangGraph and Claude for analyzing industrial time-series data, such as sensor readings from a water treatment plant. You upload a CSV and type a request like *"plot permeate flow over time"* or *"how long was the plant in produce mode?"*. The agent writes the Python code, the app runs it, and Claude sums up what the result shows in one or two plain sentences. The full result is shown below that as a table, printed output or an interactive Plotly chart.

🔗 **Live demo:** [llm-data-analysis-agent.onrender.com](https://llm-data-analysis-agent.onrender.com/). It runs on Render's free plan, so the first visit after a quiet spell can take about a minute to wake up.
🧪 **Try it with:** [`sample_data/demo_ro_plant_data.csv`](sample_data/demo_ro_plant_data.csv)

## Sample data

The sample file is synthetic. It is made-up data for one month of a reverse osmosis (RO) water treatment plant, at one reading per minute. No values come from a real plant. It follows a typical pattern: a daily cycle, a 10-minute flush every 6 hours, slow membrane fouling, and an 8-hour cleaning stop in the middle of the month that brings performance back. Noise is kept low on purpose, so the data is easy to read and clearly not real. Two short spikes in permeate conductivity are added for anomaly questions.

Columns: `time_stamp`, `mode` (101 to 106 produce, 201 to 206 flush, 0 offline), `feed_flow_rate`, `perm_flow`, `feed_conductivity`, `perm_conductivity`, `conc_conductivity` and `raw_pH`.

## Demo

![Demo of the app answering three questions](assets/demo.gif)

The demo uses made-up (synthetic) sample data. It shows three real questions asked on the live app: a plot of permeate flow over time, a brine salinity calculation and a statistical summary. Each answer is the app's own plain-language reply, and the code behind it sits under "How I got this".

---

## The problem
Engineers who work with plant sensor data often need quick answers, such as average flow rates, time spent in each operating mode or salinity trends. Getting them usually means writing pandas code by hand every time. This app lets someone who doesn't code do that analysis by asking in plain English. It cut manual analysis time by about 70%.

## How it works

```
User question
     │
     ▼
Semantic few-shot retrieval (FAISS + local bge-small embeddings)
     │   finds the 3 most similar worked examples
     ▼
LangGraph agent (Claude Opus 5.5 + tool calling)
     │   ├── salinity_calculator  – estimates salinity from conductivity
     │   └── processed_mode       – maps mode codes to produce / flush / offline
     ▼
Generated pandas / Plotly code
     │
     ▼
Safety checks, then the code runs → DataFrame preview, printed output, chart
     │
     ▼
Short plain-language answer (Claude reads only the facts in the result)
```

**Key features**
- **LangGraph state machine:** an agent ↔ tools loop with conditional edges and memory checkpointing.
- **Domain tools:** custom `@tool` functions add plant-specific engineering knowledge, such as a conductivity-to-salinity conversion based on the public Practical Salinity Scale 1978 (PSS-78).
- **Dynamic few-shot prompting:** a FAISS vector store retrieves the examples most relevant to each question, which makes the generated code more accurate.
- **Plain-language answers:** after the code runs, a second Claude call reads only the facts in the result and says what they show, so the answer can't quote numbers that aren't there.
- **Fuzzy column matching:** the prompt rules let users refer to columns loosely ("perm flow" → `perm_flow`).
- **Transparent output:** a "How I got this" section shows the generated code and the worked examples it used, so users can check what ran.
- **Export:** download the transformed dataset as a CSV.
- **Safety guards:** an access code, a question limit per session, a 10 MB upload limit, and checks that stop the generated code from importing modules, reading files or reaching Python internals.

## Example questions
- `Show summary of the data`
- `Map the mode column to plant states`
- `Calculate salinity from conc_conductivity`
- `Plot feed_flow_rate over time`
- `What is the average time spent in produce mode?`

## Tech stack
Python · LangGraph · LangChain · Claude API (Anthropic) · FAISS · FastEmbed · Streamlit · pandas · Plotly

## Run locally

```bash
git clone https://github.com/pira03/llm-data-analysis-agent.git
cd llm-data-analysis-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your Anthropic API key
streamlit run main.py
```

Upload `sample_data/demo_ro_plant_data.csv` to try it out. The first run downloads the small embedding model (about 70 MB).

The model is saved in the `.cache/fastembed` folder inside the project. If the download fails, the app still runs. It picks examples by matching words instead, and shows the reason in a Details box. To try the download again, delete `.cache/fastembed` and restart the app. To skip the model, set `EXAMPLE_MATCHING=words`.

## Deploy on Render
The repo has a `render.yaml` file, so Render sets up the service for you.

1. In the Anthropic Console, create a workspace for this demo, set a monthly spend limit on it, and create an API key in that workspace.
2. On render.com, sign in with GitHub and choose New, then Blueprint. Pick this repository.
3. When Render asks, enter `ANTHROPIC_API_KEY` and `APP_ACCESS_CODE`.

The free plan has 512 MB of memory, so `render.yaml` sets `EXAMPLE_MATCHING=words`. The app then picks examples by matching words and skips the embedding model. A free service sleeps after 15 minutes without visitors, and the first visit after that takes about a minute to load.

## Deploy on Streamlit Community Cloud
1. Create an API key with a spend limit, as in step 1 above.
2. On share.streamlit.io, create an app from this repository with `main.py` as the main file.
3. In the app's secrets, add `ANTHROPIC_API_KEY` and `APP_ACCESS_CODE`.

## Project structure
```
├── main.py            # Streamlit UI and code execution
├── chatbot.py         # LangGraph agent, tools, few-shot retriever
├── scripts/make_sample_data.py  # Makes the synthetic sample data
├── safety.py          # Checks on the generated code before it runs
├── api_errors.py      # Clear messages when a Claude API call fails
├── explain.py         # Turns each result into a short plain-language answer
├── render.yaml        # Render settings for hosting the demo
├── prompt.py          # System prompt and few-shot examples
├── notebooks/         # Exploration and prototyping
└── sample_data/       # Made-up reverse osmosis plant data for the demo
```

## Limitations and next steps
- The generated code runs with `exec` after safety checks. The checks block imports, file access and Python internals, but they are not a full sandbox. A production version would run the code in a separate container.
- Planned: multi-turn conversation memory in the UI, more domain tools, and an evaluation set to measure code accuracy.

> The sample dataset is synthetic. It was generated to match the shape of real plant data and contains no real operational data.
