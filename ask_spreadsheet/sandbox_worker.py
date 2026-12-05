"""Child-process side of the sandbox. Reads a pickle from stdin, prints one JSON line."""

from __future__ import annotations

import builtins as _b
import contextlib
import io
import json
import pickle
import sys

SAFE_BUILTIN_NAMES = [
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "bytes",
    "chr",
    "ord",
    "hash",
    "callable",
    "hasattr",
    "format",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
    "True",
    "False",
    "None",
]
ALLOWED_ROOTS = {"pandas", "numpy", "plotly", "math", "statistics", "datetime"}


def _limit_resources() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # cannot write files of any size
        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))  # CPU-seconds backstop to the wall-clock timeout
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except Exception:  # nosec B110
        pass


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_ROOTS:
        raise ImportError(f"Import of '{name}' is not allowed")
    return _b.__import__(name, globals, locals, fromlist, level)


def main() -> None:
    # Input is the parent process's own pickle (same user, same app), never user-supplied bytes.
    payload = pickle.loads(sys.stdin.buffer.read())  # nosec B301
    code, df = payload["code"], payload["df"]
    _limit_resources()
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    safe = {n: getattr(_b, n) for n in SAFE_BUILTIN_NAMES if hasattr(_b, n)}
    safe["__import__"] = _guarded_import
    env = {"__builtins__": safe, "pd": pd, "np": np, "px": px, "go": go, "df": df.copy()}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<analysis>", "exec"), env)  # nosec B102  (AST-checked code, restricted builtins, rlimits)
        res, fig = env.get("result"), env.get("fig")
        out: dict = {"ok": True, "stdout": buf.getvalue()[:2000], "kind": "none"}
        if isinstance(res, pd.Series):
            res = res.to_frame() if res.name is not None else res.rename("value").to_frame()
            res = res.reset_index()
        if isinstance(res, pd.DataFrame):
            out["kind"] = "table"
            out["table"] = res.head(1000).to_json(orient="split", date_format="iso")
        elif res is not None:
            out["kind"] = "scalar"
            out["scalar"] = str(res)[:2000]
        if fig is not None:
            if not isinstance(fig, go.Figure):
                raise TypeError("`fig` must be a plotly figure")
            out["fig"] = fig.to_json()
    except BaseException as e:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}
    sys.stdout.write("\n" + json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
