import streamlit as st
from chatbot import MainAgent, salinity_calculator, processed_mode, prepare_dataframe
from safety import extract_code, run_code, UnsafeCodeError
from langchain_core.messages import HumanMessage, SystemMessage
import uuid
import hmac
import anthropic
from api_errors import explain_api_error
from explain import build_facts, explain_result, round_text
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from prompt import system_prompt
import os
import io
import pandas as pd
import numpy as np
import plotly.express as px
import math
import traceback
from contextlib import redirect_stdout
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate


def _two_decimals(value: float) -> str:
    """Print a float with 2 decimal places, or 2 significant figures if tiny."""
    if value != 0 and abs(value) < 0.01:
        return f"{value:.2g}"
    return f"{value:.2f}"

load_dotenv()

# Each visitor can ask this many questions per browser session.
MAX_QUESTIONS = 20


@st.cache_resource
def get_agent():
    """
    Build the agent once per server process. Streamlit reruns this script on
    every click, so without the cache the few-shot examples would be embedded
    again on every click.
    """
    llm = ChatAnthropic(
        model="claude-opus-5-5",
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=16000,
        output_config={"effort": "medium"},
        # If Claude declines a request, Anthropic retries it on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )
    return MainAgent(
        llm,
        [salinity_calculator, processed_mode],
        system_prompt,
        debug=False,
    )


@st.cache_resource
def get_explainer():
    """
    A second Claude client that turns each result into one or two plain
    sentences. Low effort keeps it quick and cheap, since it only reads a
    short list of facts.
    """
    return ChatAnthropic(
        model="claude-opus-5-5",
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=4000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )


def check_access_code():
    """
    Ask for the access code before showing the app. The code comes from the
    APP_ACCESS_CODE secret. If it isn't set, for example when running
    locally, the app stays open.
    """
    expected = os.getenv("APP_ACCESS_CODE")
    if not expected or st.session_state.get("access_ok"):
        return
    code = st.text_input("Enter the access code to try the demo", type="password")
    if code and hmac.compare_digest(code, expected):
        st.session_state.access_ok = True
        st.rerun()
    if code:
        st.error("That access code isn't right.")
    st.stop()


st.title("Ask your plant data in plain English")
check_access_code()
if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY isn't set. Add it to your .env file, or to the app's secrets when deployed.")
    st.stop()
main_agent = get_agent()
if main_agent.embedding_error:
    st.info(
        "The embedding model couldn't download, so the app is picking examples "
        "by matching words instead. Answers may be a little less accurate."
    )
    with st.expander("Details"):
        st.code(main_agent.embedding_error)

st.write(
    "Upload a CSV of plant sensor readings and ask a question. "
    "Claude writes the Python code, runs it and tells you what the result shows."
)

st.write(
    "Your CSV needs a `time_stamp` column with the date and time of each reading. "
    "The app converts it to the right format. If a `mode` column is stored as "
    "decimals, ask the app to convert it to whole numbers."
)
st.caption(
    "No file to hand? Download the "
    "[synthetic sample file](https://github.com/pira03/llm-data-analysis-agent/raw/main/sample_data/demo_ro_plant_data.csv). "
    "It is made-up data for one month of a water treatment plant."
)


st.header("Upload your CSV file")
uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

# Load CSV from uploaded file
if uploaded_file is not None and "df" not in st.session_state:
    try:
        df = prepare_dataframe(pd.read_csv(uploaded_file))
        st.session_state.df = df
        st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns.")
        st.dataframe(df.head())
    except Exception as e:
        st.error("This file couldn't be read as a CSV with a time_stamp column.")
        with st.expander("Details"):
            st.text(str(e))

if "df" in st.session_state:
    st.header("Ask a question about your data")
    questions_used = st.session_state.get("questions_used", 0)
    questions_left = st.empty()
    questions_left.caption(f"Questions left in this session: {MAX_QUESTIONS - questions_used}")
    user_input = st.text_input("Enter your command or question:")

    if st.button("Run") and user_input.strip():
        if questions_used >= MAX_QUESTIONS:
            st.warning("You've reached the question limit for this session. Thanks for trying the demo.")
            st.stop()
        st.session_state.questions_used = questions_used + 1
        questions_left.caption(f"Questions left in this session: {MAX_QUESTIONS - questions_used - 1}")

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        relevant_few_shots = main_agent.example_selector.select_examples({"input": user_input})

        example_prompt = PromptTemplate(
            input_variables=["input", "output"],
            template="Question: {input}\nAnswer: {output}"
        )

        few_shot_prompt = FewShotPromptTemplate(
            example_selector=main_agent.example_selector,
            example_prompt=example_prompt,
            input_variables=["input"],
            prefix="Here are some examples of similar questions and their answers:",
            suffix="Question: {input}\nAnswer:"
        )

        prompt = few_shot_prompt.format(input=user_input)

        messages = [
            SystemMessage(system_prompt),
            HumanMessage(prompt)
        ]

        try:
            ai_response = main_agent.graph_agent.invoke({"messages": messages}, config=config)
        except anthropic.APIError as error:
            message, details = explain_api_error(error)
            st.error(message)
            with st.expander("Details"):
                st.code(details)
            st.stop()

        last_message = ai_response['messages'][-1]
        if last_message.response_metadata.get("stop_reason") == "refusal":
            st.error("Claude declined this request. Please try a different question.")
            st.stop()

        # Claude's answer can hold more than the code, so keep only the code.
        generated_code = extract_code(last_message.text)

        # The plain-language answer goes at the top, once the result is known.
        answer_box = st.container()

        # The only things the generated code can use
        exec_namespace = {"df": st.session_state.get("df", None),
                          # Pass the plain functions. The LangChain tool objects
                          # can't be used with pandas .apply().
                          "salinity_calculator": salinity_calculator.func,
                          "processed_mode": processed_mode.func,
                          "pd": pd,
                          "np": np,
                          "px": px,
                          "math": math
                          }

        df_before = exec_namespace["df"].copy() if exec_namespace["df"] is not None else None
        columns_before = list(df_before.columns) if df_before is not None else []
        code_ran = False
        output_buffer = io.StringIO()
        try:
            # Show numbers with 2 decimal places in printed tables. This only
            # changes how numbers are printed; the data itself is not rounded.
            with redirect_stdout(output_buffer), pd.option_context(
                    "display.float_format", _two_decimals):
                run_code(generated_code, exec_namespace)
            code_ran = True
        except UnsafeCodeError as e:
            st.error(f"This code wasn't run for safety reasons. {e}")
        except Exception as e:
            st.error("The generated code hit an error. Try rewording your question.")
            with st.expander("Details"):
                st.text(f"{type(e).__name__}: {e}")
                st.text(traceback.format_exc())

        # Get captured output
        captured_output = round_text(output_buffer.getvalue().strip())
        if captured_output:
            st.subheader("Output")
            st.code(captured_output)

        # Display Plotly figure
        if "fig" in exec_namespace:
            st.subheader("Plot")
            st.plotly_chart(exec_namespace["fig"], width="stretch")

        # Keep the updated DataFrame only if the code left a DataFrame behind.
        # The preview always starts folded. Its label says when the question
        # changed the data, for example by adding a column.
        if isinstance(exec_namespace.get("df"), pd.DataFrame):
            st.session_state.df = exec_namespace["df"]
            data_changed = df_before is None or not exec_namespace["df"].equals(df_before)
            label = "Data preview (updated)" if data_changed else "Data preview"
            with st.expander(label, expanded=False):
                st.dataframe(exec_namespace["df"].head(10))

        if code_ran:
            facts = build_facts(
                user_input,
                captured_output,
                columns_before,
                exec_namespace.get("df"),
                exec_namespace.get("fig"),
            )
            with answer_box:
                st.subheader("Answer")
                with st.spinner("Writing a short answer..."):
                    try:
                        answer = explain_result(get_explainer(), facts)
                    except Exception:
                        answer = None
                if answer:
                    # Escape $ so Streamlit doesn't read it as a math formula.
                    st.write(answer.replace("$", "\\$"))
                else:
                    st.caption("A short answer isn't available this time. The result is below.")

        with st.expander("How I got this"):
            st.write("**The code Claude wrote and ran**")
            st.code(generated_code, language="python")
            if relevant_few_shots:
                st.write("**Similar worked examples it used as a guide**")
                for ex in relevant_few_shots:
                    st.write(f"**Q:** {ex['input']}")
                    st.code(ex['output'], language="python")


if "df" in st.session_state and st.button("Save as CSV"):
    csv = st.session_state.df.to_csv(index=False).encode("utf-8")
    st.download_button(label="Download CSV", data=csv, file_name="data.csv", mime="text/csv")
