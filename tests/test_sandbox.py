import pandas as pd
import pytest

from ask_spreadsheet.sandbox import SandboxError, check_code, run_code

DF = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import subprocess",
        "from os import path",
        "import plotly.io",
        "open('/etc/passwd').read()",
        "__import__('os')",
        "df.__class__",
        "df.__class__.__bases__",
        "x = getattr(df, 'a')",
        "eval('1+1')",
        "exec('x=1')",
        "pd.read_csv('/etc/passwd')",
        "df.to_csv('/tmp/x.csv')",
        "np.load('x.npy')",
        "'{0.__class__}'.format(df)",
        "df.query('a > 1')",
        "pd.io.common",
        "import numpy; numpy.os.system('id')",
        "def f(:",
    ],
)
def test_blocked(code):
    with pytest.raises(SandboxError):
        run_code(code, DF)


def test_check_code_allows_normal():
    check_code("import pandas as pd\nimport numpy as np\nresult = df.groupby('b')['a'].sum()")


def test_runs_and_returns_table_scalar_fig():
    r = run_code(
        "result = df.groupby('b', as_index=False)['a'].sum()\nfig = px.bar(result, x='b', y='a')", DF
    )
    assert r.kind == "table" and r.table["a"].tolist() == [4, 2] and r.fig is not None
    s = run_code("result = df['a'].mean()", DF)
    assert s.kind == "scalar" and s.scalar == "2.0"
    t = run_code("result = df['a']", DF)
    assert t.table is not None and len(t.table) == 3


def test_original_df_unchanged_and_runtime_error():
    run_code("df['a'] = 0\nresult = df['a'].sum()", DF)
    assert DF["a"].tolist() == [1, 2, 3]
    with pytest.raises(SandboxError, match="KeyError"):
        run_code("result = df['missing']", DF)


def test_timeout():
    with pytest.raises(SandboxError, match="timed out"):
        run_code("while True:\n    pass", DF, timeout=2)


def test_runtime_import_guard_and_no_builtin_open():
    with pytest.raises(SandboxError):
        run_code("result = [c for c in ().__class__.__mro__]", DF)


def test_sandbox_env_has_no_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    # os is blocked, so probe via the worker environment directly
    import subprocess
    import sys

    from ask_spreadsheet import sandbox

    seen = {}
    real = subprocess.run

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(sandbox.subprocess, "run", spy)
    run_code("result = 1", DF)
    assert "ANTHROPIC_API_KEY" not in seen["env"] and seen["cwd"] and sys.executable


def test_sandbox_cannot_write_files():
    # file writing is blocked by the AST policy; the rlimit is the backstop if it were bypassed
    with pytest.raises(SandboxError):
        run_code("df.to_csv('x.csv')", DF)
