"""
Safety checks for the code that the model writes.

The app runs the model's code with exec(). These checks make that much
safer for a public demo:
- The code can't import anything or reach Python's internals.
- The code can't read or write files, so it can't read the secrets file.
- Only a small set of built-in functions is available.

This is a strong guard, not a full sandbox. A fully isolated setup would
run the code in a separate container.
"""
import ast
import builtins
import re

# Built-in functions that analysis code needs. Anything not listed here,
# such as open, eval, exec, __import__ and getattr, is not available.
ALLOWED_BUILTINS = [
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
    "float", "format", "frozenset", "int", "isinstance", "len", "list",
    "map", "max", "min", "print", "range", "repr", "reversed", "round",
    "set", "slice", "sorted", "str", "sum", "tuple", "zip", "type",
    "hasattr", "callable", "iter", "next", "pow", "ord", "chr",
    "Exception", "ValueError", "TypeError", "KeyError", "ZeroDivisionError",
]
SAFE_BUILTINS = {name: getattr(builtins, name) for name in ALLOWED_BUILTINS}

# Names and attributes the code may not use. They reach the operating
# system, read or write files, or run other code.
BLOCKED_NAMES = {
    "os", "sys", "subprocess", "shutil", "socket", "builtins", "importlib",
    "environ", "getenv", "system", "popen", "open", "eval", "exec",
    "compile", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "help",
    # File reading and writing in pandas, numpy and plotly
    "load", "loadtxt", "genfromtxt", "fromfile", "memmap", "save",
    "savez", "savetxt", "tofile", "to_csv", "to_pickle", "to_parquet",
    "to_excel", "to_sql", "to_hdf", "to_feather", "to_stata",
    "write_html", "write_image", "write_json",
}


class UnsafeCodeError(Exception):
    """Raised when the model's code fails a safety check."""


def extract_code(text: str) -> str:
    """
    Return only the Python code from the model's answer.

    Models often wrap code in ``` fences or add a sentence before it.
    If there is a fenced block, use the first one. Otherwise use the
    whole answer.
    """
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def check_code(code: str) -> None:
    """Raise UnsafeCodeError if the code breaks a safety rule."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCodeError(f"The generated code isn't valid Python: {e.msg}") from e

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("The generated code tried to import a module.")

        name = None
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
        if name is None:
            continue

        if name.startswith("__"):
            raise UnsafeCodeError("The generated code tried to use Python internals.")
        if name in BLOCKED_NAMES or name.startswith("read_"):
            raise UnsafeCodeError(f"The generated code used something that isn't allowed: {name}")


def run_code(code: str, namespace: dict) -> None:
    """Check the code, then run it with only the safe built-in functions."""
    check_code(code)
    namespace["__builtins__"] = SAFE_BUILTINS
    exec(code, namespace)
