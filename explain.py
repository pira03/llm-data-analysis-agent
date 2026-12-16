"""
Turn the result of a question into one or two plain sentences.

After the generated code runs, the app collects the facts the result
produced (printed output, new columns, the numbers behind a chart) and
asks Claude to say what they show. Claude only sees those facts, so the
answer can't mention numbers that aren't in the result.
"""
import re

import pandas as pd

EXPLAIN_SYSTEM_PROMPT = """You explain the result of a data analysis to someone who doesn't code.
Write one or two short, plain sentences on what the result shows.
Rules:
- Use only the facts you are given. Every number you write must appear in the facts.
- The numbers are already rounded. Write them exactly as given.
- Don't add units. The units of the data aren't known.
- Don't describe the code or how the result was made.
- Don't give advice and don't guess at causes.
- If the facts don't show anything clear, say in one sentence what was produced.
Return only the sentences, with no heading or list."""

MAX_PRINTED_CHARS = 3000
MAX_TRACES = 5


def _numbers(values) -> pd.Series | None:
    """Return the values as numbers, or None if they aren't numeric."""
    series = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(series):
        return None
    series = pd.to_numeric(series, errors="coerce").dropna()
    return series if len(series) else None


# A decimal number with three or more digits after the point, not part of a
# date, a version number or a longer run of digits.
LONG_DECIMAL = re.compile(r"(?<![\d.])-?\d+\.\d{3,}(?![\d.])")


def format_number(value) -> str:
    """Show a number with at most 2 decimal places.

    Whole numbers keep no decimals (43200). Values below 0.01 keep 2
    significant figures, so they don't show as 0.00. Only the display
    changes; the data itself is never rounded.
    """
    value = float(value)
    if not pd.notna(value) or value in (float("inf"), float("-inf")):
        return str(value)
    if value == int(value):
        return f"{value:.0f}"
    if abs(value) < 0.01:
        return f"{value:.2g}"
    text = f"{value:.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def round_text(text: str) -> str:
    """Shorten long decimals in printed output, e.g. 4771.632777 to 4771.63."""
    return LONG_DECIMAL.sub(lambda m: format_number(float(m.group())), text)


_round = format_number
_round_text = round_text


def _describe(series: pd.Series) -> str:
    stats = series.describe()
    return ", ".join(f"{name} {_round(value)}" for name, value in stats.items())


def build_facts(question, printed, columns_before, df_after, fig) -> str:
    """Collect what the result shows, as plain text for Claude to read."""
    facts = [f"Question: {question}"]

    if printed:
        rounded = _round_text(printed)
        text = rounded[:MAX_PRINTED_CHARS]
        if len(rounded) > MAX_PRINTED_CHARS:
            text += "\n(output cut short)"
        facts.append(f"Printed output:\n{text}")

    if isinstance(df_after, pd.DataFrame):
        new_columns = [c for c in df_after.columns if c not in columns_before]
        for column in new_columns:
            values = _numbers(df_after[column])
            if values is not None:
                facts.append(f"New column '{column}': {_describe(values)}")
            else:
                counts = df_after[column].astype(str).value_counts().head(5)
                listed = ", ".join(f"{k}: {v}" for k, v in counts.items())
                facts.append(f"New column '{column}', most common values: {listed}")
        facts.append(f"The table now has {len(df_after)} rows and {len(df_after.columns)} columns.")

    if fig is not None:
        if fig.layout.title and fig.layout.title.text:
            facts.append(f"Chart title: {fig.layout.title.text}")
        for axis in ("xaxis", "yaxis"):
            axis_title = getattr(fig.layout, axis).title.text
            if axis_title:
                facts.append(f"Chart {axis[0]} axis: {axis_title}")
        for trace in list(fig.data)[:MAX_TRACES]:
            name = trace.name or trace.type
            for axis in ("y", "x"):
                values = getattr(trace, axis, None)
                if values is None:
                    continue
                numbers = _numbers(values)
                if numbers is not None:
                    facts.append(f"Chart series '{name}', {axis} values: {_describe(numbers)}")
                    break

    return "\n\n".join(facts)


def explain_result(llm, facts: str) -> str | None:
    """Ask Claude for a short plain-language answer. Return None if it declines."""
    response = llm.invoke([("system", EXPLAIN_SYSTEM_PROMPT), ("human", facts)])
    if response.response_metadata.get("stop_reason") == "refusal":
        return None
    text = response.text.strip()
    return text or None
