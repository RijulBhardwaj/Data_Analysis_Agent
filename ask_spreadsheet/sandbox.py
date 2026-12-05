"""Restricted execution of LLM-written pandas code.

Defence in depth:
1. `check_code` - AST allow/deny rules (imports limited to pandas/numpy/plotly, no dunder or
   private attributes, no file/network/OS/introspection names, no dunder-bearing strings).
2. The code runs in a separate Python process (`sandbox_worker`) with a minimal builtins table,
   memory/CPU/file-size/open-file rlimits, an empty environment (API keys are not inherited),
   an isolated interpreter and throwaway working directory and a hard wall-clock timeout (process is killed).

This is a best-effort guard for a personal analysis tool, not a security boundary for hostile
multi-tenant use. Run the app in a container if you expose it publicly.
"""

from __future__ import annotations

import ast
import io as _io
import json
import pickle
import subprocess  # nosec B404
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ALLOWED_IMPORTS = {"pandas", "numpy", "plotly", "math", "statistics", "datetime"}
ALLOWED_IMPORT_PREFIXES = ("plotly.express", "plotly.graph_objects", "plotly.graph_objs", "plotly")

FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "memoryview",
    "help",
    "exit",
    "quit",
    "type",
    "object",
    "classmethod",
    "staticmethod",
    "property",
    "super",
    "os",
    "sys",
    "subprocess",
    "socket",
    "builtins",
    "importlib",
    "pickle",
    "shutil",
    "pathlib",
    "requests",
    "urllib",
}
FORBIDDEN_ATTRS = {
    # pandas / numpy / plotly I/O and evaluation
    "eval",
    "query",
    "pipe",
    "read_csv",
    "read_excel",
    "read_json",
    "read_pickle",
    "read_parquet",
    "read_sql",
    "read_html",
    "read_table",
    "read_clipboard",
    "read_feather",
    "read_hdf",
    "read_fwf",
    "read_xml",
    "read_sas",
    "read_spss",
    "read_stata",
    "read_orc",
    "to_csv",
    "to_excel",
    "to_pickle",
    "to_parquet",
    "to_sql",
    "to_hdf",
    "to_feather",
    "to_clipboard",
    "to_stata",
    "to_xml",
    "to_latex",
    "to_gbq",
    "to_orc",
    "load",
    "save",
    "savez",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "tofile",
    "memmap",
    "fromregex",
    "write_html",
    "write_image",
    "write_json",
    "show",
    "format",
    "format_map",
    "io",
    "os",
    "sys",
    "compat",
    "testing",
    "util",
    "core",
    "ctypeslib",
    "lib",
    "f2py",
    "distutils",
    "__class__",
    "mro",
}


class SandboxError(Exception):
    """Raised for rejected code, runtime errors or timeouts (message is user-readable)."""


def check_code(code: str) -> None:
    """Raise SandboxError if the code violates the policy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SandboxError(f"Syntax error: {e.msg} (line {e.lineno})") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                _check_module(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise SandboxError("Relative imports are not allowed.")
            _check_module(node.module or "")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxError(f"Access to private/dunder attribute '{node.attr}' is not allowed.")
            if node.attr in FORBIDDEN_ATTRS:
                raise SandboxError(f"Attribute '{node.attr}' is not allowed.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise SandboxError(f"Name '{node.id}' is not allowed.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise SandboxError("Strings containing '__' are not allowed.")
        elif isinstance(
            node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)
        ):
            raise SandboxError(f"'{type(node).__name__}' is not allowed.")


def _check_module(name: str) -> None:
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise SandboxError(
            f"Import of '{name}' is not allowed (only pandas, numpy, plotly, math, statistics, datetime)."
        )
    if root == "plotly" and name not in (
        "plotly",
        "plotly.express",
        "plotly.graph_objects",
        "plotly.graph_objs",
    ):
        raise SandboxError(f"Import of '{name}' is not allowed.")


@dataclass
class SandboxResult:
    kind: str  # "table" | "scalar" | "none"
    table: pd.DataFrame | None = None
    scalar: str | None = None
    fig: object | None = None  # plotly Figure
    stdout: str = ""


_WORKER_CMD = (
    "import sys; sys.path.insert(0, {root!r}); from ask_spreadsheet.sandbox_worker import main; main()"
)


def run_code(code: str, df: pd.DataFrame, timeout: float = 15.0) -> SandboxResult:
    """Check then execute code with `df` bound; code should set `result` and/or `fig`."""
    check_code(code)
    root = str(Path(__file__).resolve().parent.parent)
    payload = pickle.dumps({"code": code, "df": df})
    try:
        with tempfile.TemporaryDirectory(prefix="sbx_") as scratch:
            proc = subprocess.run(  # nosec B603
                [sys.executable, "-I", "-c", _WORKER_CMD.format(root=root)],
                input=payload,
                capture_output=True,
                timeout=timeout,
                cwd=scratch,  # empty throwaway cwd
                env={
                    "PATH": "",
                    "HOME": scratch,
                    "TMPDIR": scratch,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },  # no inherited secrets/API keys
            )
    except subprocess.TimeoutExpired as e:
        raise SandboxError(f"Code timed out after {timeout:.0f}s and was stopped.") from e
    out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    line = out[-1] if out else ""
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise SandboxError("Sandbox failed: " + (err[-1] if err else "no output")) from None
    if not msg.get("ok"):
        raise SandboxError(msg.get("error", "Unknown error"))
    fig = None
    if msg.get("fig"):
        import plotly.io as pio

        fig = pio.from_json(msg["fig"])
    table = pd.read_json(_io.StringIO(msg["table"]), orient="split") if msg.get("table") else None
    return SandboxResult(msg["kind"], table, msg.get("scalar"), fig, msg.get("stdout", ""))
