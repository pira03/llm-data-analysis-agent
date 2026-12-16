import streamlit as st
from chatbot import MainAgent, salinity_calculator, processed_mode, prepare_dataframe
from safety import extract_code, run_code, UnsafeCodeError
from langchain_core.messages import HumanMessage, SystemMessage
import uuid
import hmac
import anthropic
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


st.title("Plant Time Series Data Analysis")
check_access_code()
main_agent = get_agent()
if main_agent.embedding_error:
    st.info(
        "The embedding model couldn't download, so the app is picking examples "
        "by matching words instead. Answers may be a little less accurate."
    )
    with st.expander("Details"):
        st.code(main_agent.embedding_error)

st.write("This is a simple app to analyze plant data.")

st.write("""Please make sure your csv file has the following columns:
- time_stamp: should be a datetime style, the app will automatically convert it to the correct format.
- mode: if is float, ask agent to convert it to a integer.
""")


st.header("Upload Your CSV File")
uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

# Load CSV from uploaded file
if uploaded_file is not None and "df" not in st.session_state:
    try:
        df = prepare_dataframe(pd.read_csv(uploaded_file))
        st.session_state.df = df
        st.success(f"CSV loaded successfully! Shape: {df.shape}")
        st.dataframe(df.head())
    except Exception as e:
        st.error("This file couldn't be read as a CSV with a time_stamp column.")
        with st.expander("Details"):
            st.text(str(e))

if "df" in st.session_state:
    st.header("Ask Questions About Your Data")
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

        # Show retrieved examples before running the LLM
        if relevant_few_shots:
            st.subheader("Retrieved Few-Shot Examples")
            for ex in relevant_few_shots:
                st.write(f"**Q:** {ex['input']}")
                st.code(ex['output'], language="python")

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
        except anthropic.AuthenticationError:
            st.error("The app's Claude API key is missing or wrong.")
            st.stop()
        except anthropic.RateLimitError:
            st.error("The demo is busy right now. Please try again in a minute.")
            st.stop()
        except anthropic.APIError:
            st.error("The AI service couldn't answer right now. Please try again later.")
            st.stop()

        last_message = ai_response['messages'][-1]
        if last_message.response_metadata.get("stop_reason") == "refusal":
            st.error("Claude declined this request. Please try a different question.")
            st.stop()

        # Claude's answer can hold more than the code, so keep only the code.
        generated_code = extract_code(last_message.text)
        st.code(generated_code, language="python")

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

        output_buffer = io.StringIO()
        try:
            with redirect_stdout(output_buffer):
                run_code(generated_code, exec_namespace)
        except UnsafeCodeError as e:
            st.error(f"This code wasn't run for safety reasons. {e}")
        except Exception as e:
            st.error("The generated code hit an error. Try rewording your question.")
            with st.expander("Details"):
                st.text(f"{type(e).__name__}: {e}")
                st.text(traceback.format_exc())

        # Get captured output
        captured_output = output_buffer.getvalue().strip()
        if captured_output:
            st.subheader("Output")
            st.code(captured_output)

        # Keep the updated DataFrame only if the code left a DataFrame behind
        if isinstance(exec_namespace.get("df"), pd.DataFrame):
            st.session_state.df = exec_namespace["df"]
            st.subheader("DataFrame preview")
            st.dataframe(exec_namespace["df"].head(10))

        # Display Plotly figure
        if "fig" in exec_namespace:
            st.subheader("Plot")
            st.plotly_chart(exec_namespace["fig"], use_container_width=True)


if "df" in st.session_state and st.button("Save as CSV"):
    csv = st.session_state.df.to_csv(index=False).encode("utf-8")
    st.download_button(label="Download CSV", data=csv, file_name="data.csv", mime="text/csv")
