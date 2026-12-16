
from dotenv import load_dotenv
import plotly.express as px
import pandas as pd
from langchain_core.tools import tool
import numpy as np
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
import json
import math
import os
import re
import uuid
from langchain_community.vectorstores import FAISS
from langchain_core.example_selectors import BaseExampleSelector, SemanticSimilarityExampleSelector
from langchain_core.embeddings import Embeddings
from prompt import few_shots



# Practical Salinity Scale 1978 (PSS-78), a public standard for converting
# conductivity to salinity. Source: Fofonoff and Millard (1983), "Algorithms
# for computation of fundamental properties of seawater", UNESCO Technical
# Papers in Marine Science 44, with the low-salinity extension from Hill,
# Dauphinee and Woods (1986), IEEE Journal of Oceanic Engineering 11(1).
PSS78_A = (0.0080, -0.1692, 25.3851, 14.0941, -7.0261, 2.7081)
PSS78_B = (0.0005, -0.0056, -0.0066, -0.0375, 0.0636, -0.0144)
PSS78_C = (0.6766097, 2.00564e-2, 1.104259e-4, -6.9698e-7, 1.0031e-9)
PSS78_K = 0.0162
STANDARD_SEAWATER_MS_CM = 42.914  # conductivity of salinity 35 at 15 °C


def practical_salinity(conductivity_us_cm, temperature_c=25.0):
    """PSS-78 practical salinity at surface pressure. Conductivity in µS/cm."""
    t = temperature_c
    ratio = (conductivity_us_cm / 1000.0) / STANDARD_SEAWATER_MS_CM
    rt = ratio / sum(c * t ** i for i, c in enumerate(PSS78_C))
    root = math.sqrt(max(rt, 0.0))
    f = (t - 15) / (1 + PSS78_K * (t - 15))
    salinity = sum(a * root ** i for i, a in enumerate(PSS78_A)) + f * sum(
        b * root ** i for i, b in enumerate(PSS78_B)
    )
    if salinity < 2:
        # Hill et al. (1986) correction for fresh and brackish water.
        x, y = 400 * rt, 100 * rt
        salinity -= PSS78_A[0] / (1 + 1.5 * x + x ** 2) + PSS78_B[0] * f / (
            1 + y ** 0.5 + y ** 1.5
        )
    return max(salinity, 0.0)


@tool
def salinity_calculator(conductivity: float) -> float:
    """
    Calculate salinity from a single conductivity measurement.

    This function estimates the salinity of a solution (e.g., feed water,
    permeate or concentrate) from its electrical conductivity in µS/cm, using
    the public Practical Salinity Scale 1978 (PSS-78) with the Hill et al. (1986)
    low-salinity extension. Water temperature is assumed to be 25 °C.

    Parameters
    ----------
    conductivity : float
        Electrical conductivity of the solution (µS/cm).
        Typically sourced from columns like 'conc_conductivity', 'perm_conductivity', or 'feed_conductivity'.

    Returns
    -------
    float
        Estimated salinity in mg/L (practical salinity times 1000, close to mg/L for these waters).

    Notes
    -----
    - Non-numeric or missing values should be handled before calling this function.
    - Designed to work with individual float values (not pandas Series).
    """
    return practical_salinity(float(conductivity)) * 1000


@tool
def processed_mode(mode: int) -> str:
    """
    Map a numeric system mode code to a human-readable operational state.

    The dataset contains a 'mode' column representing system operation codes. 
    This function converts these numeric codes into descriptive states:
    'produce', 'flush', or 'offline'.

    Parameters
    ----------
    mode : int
        Numeric mode code from the 'mode' column in the dataset.

    Returns
    -------
    str
        Operational state corresponding to the code:
        - "produce" for mode codes 101–106
        - "flush" for mode codes 201–206
        - "offline" for all other codes (for example 0)

    Notes
    -----
    - Only integer values are valid; non-integer entries should be converted before calling.
    - Useful for transforming the 'mode' column into human-readable state labels 
      for analysis or visualization.
    """
    if 101 <= mode <= 106:
        return "produce"
    elif 201 <= mode <= 206:
        return "flush"
    else:
        return "offline"




# Where the embedding model is saved. A folder inside the project, so it
# survives restarts and is easy to delete. Set FASTEMBED_CACHE_PATH to change it.
EMBEDDING_CACHE_DIR = os.getenv(
    "FASTEMBED_CACHE_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "fastembed"),
)


class EmbeddingLoadError(RuntimeError):
    """The embedding model could not be downloaded or loaded."""


class LocalEmbeddings(Embeddings):
    """
    Free embeddings that run on the server, with no API key.

    Anthropic has no embeddings API, so the few-shot search uses a small
    open model (BAAI/bge-small-en-v1.5, about 70 MB) through FastEmbed.
    The model downloads from Hugging Face on first use and is then cached
    in EMBEDDING_CACHE_DIR.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str = EMBEDDING_CACHE_DIR):
        from fastembed import TextEmbedding
        from loguru import logger as fastembed_logger

        # FastEmbed logs the real download error and then raises a vague
        # "could not load model" error. Collect the log lines so the message
        # we show says what actually went wrong.
        problems = []
        sink_id = fastembed_logger.add(
            lambda message: problems.append(message.record["message"]),
            level="ERROR",
        )
        try:
            self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        except Exception as error:
            reasons = [
                line.replace(" Falling back to other sources.", "")
                for line in dict.fromkeys(problems)
                if "sleeping for" not in line
            ]
            details = "\n".join(reasons) or str(error)
            raise EmbeddingLoadError(
                f"Could not load the embedding model {model_name}.\n"
                f"Cache folder: {cache_dir}\n"
                f"Reason: {details}"
            ) from error
        finally:
            fastembed_logger.remove(sink_id)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class KeywordExampleSelector(BaseExampleSelector):
    """
    Backup example picker for when the embedding model can't load.

    It picks the few-shot examples that share the most words with the
    question. Less smart than the embedding search, but it needs no
    download, so the app keeps working.
    """

    def __init__(self, examples, k=3):
        self.examples = examples
        self.k = k

    @staticmethod
    def _words(text):
        return set(re.findall(r"[a-z0-9_]+", str(text).lower()))

    def add_example(self, example):
        self.examples.append(example)

    def select_examples(self, input_variables):
        question = self._words(input_variables.get("input", ""))
        scored = [
            (len(question & self._words(example["input"])), index)
            for index, example in enumerate(self.examples)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.examples[index] for _, index in scored[: self.k]]


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


class MainAgent:
    def __init__(self, model, tools, system_prompt=None, debug=False):

        self.system_prompt = system_prompt
        self.debug = debug

        # Build the example selector. It embeds the few-shot examples once
        # and stores them in a FAISS index. If the embedding model can't be
        # downloaded, fall back to simple word matching so the app still runs.
        self.embedding_error = None
        self.embeddings = None
        # On small hosts, set EXAMPLE_MATCHING=words to skip the embedding
        # model. It saves memory and start-up time, at a small cost in accuracy.
        if os.getenv("EXAMPLE_MATCHING", "").strip().lower() == "words":
            self.example_selector = KeywordExampleSelector(few_shots, k=3)
            print("EXAMPLE_MATCHING=words, so the app picks examples by matching words.")
        else:
            try:
                self.embeddings = LocalEmbeddings()
                self.example_selector = SemanticSimilarityExampleSelector.from_examples(
                    examples=few_shots,
                    embeddings=self.embeddings,
                    input_keys=["input"],
                    k=3,
                    vectorstore_cls=FAISS,
                )
            except EmbeddingLoadError as error:
                self.embedding_error = str(error)
                self.embeddings = None
                self.example_selector = KeywordExampleSelector(few_shots, k=3)
                print(f"Warning: {error}\nUsing word matching to pick examples instead.")


        # build state graph
        graph_agent = StateGraph(AgentState)
        graph_agent.add_node("agent", self.call_agent)
        graph_agent.add_node("tools", self.call_tools)
        graph_agent.add_conditional_edges(
            "agent",
            self.is_tool_call,
            {True: "tools", False: END}
        )
        graph_agent.add_edge("tools", "agent")
        graph_agent.set_entry_point("agent")


        self.memory = MemorySaver()
        self.graph_agent = graph_agent.compile(checkpointer=self.memory)

        # setup the tools
        self.tools = {tool.name: tool for tool in tools}
        callable_tools = [t.func if hasattr(t, "func") else t for t in tools]

        if self.debug:
            print("\nTools loaded:", list(self.tools.keys()))

        # setup the model with tools bound
        self.model = model.bind_tools(callable_tools)

    def call_agent(self, state: AgentState) -> AgentState:
        messages = state["messages"]

        # prepend system prompt once
        if self.system_prompt and not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=self.system_prompt)] + messages

        response = self.model.invoke(messages)
        if self.debug:
            print(f"\nAgent response: {response}")

        return {"messages": [response]}

    def is_tool_call(self, state: AgentState) -> bool:
        last_message = state["messages"][-1]
        return bool(last_message.tool_calls)

    def call_tools(self, state: AgentState) -> AgentState:
        tool_calls = state["messages"][-1].tool_calls
        results = []

        for tool in tool_calls:
            if tool["name"] not in self.tools:
                result = "Invalid tool found. Please retry"
            else:
                args = tool["args"]
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        if self.debug:
                            print(f"Failed to parse args for tool {tool['name']}: {args}")
                result = self.tools[tool["name"]].invoke(args)

            results.append(
                ToolMessage(
                    tool_call_id=tool["id"],
                    name=tool["name"],
                    content=str(result),
                )
            )

        if self.debug:
            print(f"\nTools returned: {results}")
        return {"messages": results}


def run_agent(main_agent, user_input): 

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    
    # Format the user message
    user_message = HumanMessage(user_input)
    
    # Get response from the agent
    ai_response = main_agent.graph_agent.invoke(user_message, config=config)
    
    # Get the code generated by the agent
    generated_code = ai_response['messages'][-1].content
    print(f"\nAGENT generated code:\n{generated_code}")
    
     # Execute in a separate namespace
    exec_namespace = {}
    exec(generated_code, exec_namespace)

    # Show DataFrame if created
    if 'df' in exec_namespace:
        print("\nAGENT sees the DataFrame:")
        print(exec_namespace['df'].head(10))

    if 'fig' in exec_namespace:
        exec_namespace['fig'].show()



# -------------------------------
# CSV Loading and Management
# -------------------------------
def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean column names and turn the time column into a datetime column
    with no time zone. Works with pandas 2 and pandas 3.
    """
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'time_stamp': 't_stamp'})
    df['t_stamp'] = pd.to_datetime(df['t_stamp'], errors='coerce')
    df = df.dropna(subset=['t_stamp'])
    if isinstance(df['t_stamp'].dtype, pd.DatetimeTZDtype):
        df['t_stamp'] = df['t_stamp'].dt.tz_localize(None)
    return df


def load_csv_from_path(file_path: str) -> tuple[pd.DataFrame, str]:
    """
    Load CSV from file path and return DataFrame with success/error message
    """
    try:
        df = prepare_dataframe(pd.read_csv(file_path.strip()))
        return df, f"CSV loaded from {file_path}"
    except Exception as e:
        return None, f"Error loading CSV: {str(e)}"

def save_csv(df: pd.DataFrame, filename: str = "updated_data.csv") -> str:
    """
    Save DataFrame to CSV file
    """
    try:
        df.to_csv(filename, index=False)
        return f"CSV saved successfully as {filename}!"
    except Exception as e:
        return f"Error saving CSV: {str(e)}"