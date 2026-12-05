import numpy as np
import pandas as pd
import pytest

from ask_spreadsheet import charts, cleaning, profile, samples
from ask_spreadsheet import io as sio


def test_profile_basic():
    df = pd.DataFrame({"a": [1, 2, 2, None], "b": ["x", "y", "x", "x"], "c": [1.0, 2.0, 3.0, 4.0]})
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    p = profile.profile(df)
    assert p["rows"] == 5 and p["duplicate_rows"] == 1 and p["missing_cells"] == 1
    cols = p["columns"].set_index("column")
    assert cols.loc["a", "missing"] == 1 and cols.loc["b", "kind"] == "categorical"
    assert list(p["correlations"].columns) == ["a", "c"]
    assert p["top_categories"]["b"].iloc[0]["b"] == "x"


def test_strong_correlations():
    df = pd.DataFrame({"x": range(10), "y": range(10), "z": np.random.default_rng(0).normal(size=10)})
    pairs = profile.strong_correlations(df.corr())
    assert pairs[0][:2] == ("x", "y")


def test_cleaning_pipeline():
    df = samples.make_messy_customers()
    d, _ = cleaning.drop_duplicates(df)
    assert len(d) == len(df) - 12
    f, log = cleaning.fix_dtypes(d)
    assert pd.api.types.is_numeric_dtype(f["monthly_spend"])
    assert pd.api.types.is_datetime64_any_dtype(f["signup_date"])
    assert str(f["is_active"].dtype) == "boolean"
    assert f["name"].str.endswith(" ").sum() == 0
    g, _ = cleaning.fill_missing(f, {"age": ("median", None), "plan": ("constant", "Unknown")})
    assert g["age"].isna().sum() == 0 and g["plan"].isna().sum() == 0
    h, _ = cleaning.fill_missing(f, {"age": ("drop rows", None)})
    assert h["age"].notna().all() and len(h) < len(f)


def test_fill_numeric_on_text_skipped():
    df = pd.DataFrame({"t": ["a", None]})
    out, log = cleaning.fill_missing(df, {"t": ("mean", None)})
    assert out["t"].isna().sum() == 1 and "skipped" in log[0]


def test_io_roundtrip_and_errors():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert sio.load_table("t.csv", sio.to_csv_bytes(df)).equals(df)
    x = sio.load_table("t.xlsx", sio.to_xlsx_bytes(df))
    assert list(x["a"]) == [1, 2]
    with pytest.raises(ValueError):
        sio.load_table("t.pdf", b"x")
    with pytest.raises(ValueError):
        sio.load_table("t.csv", b"")


def test_semicolon_and_latin1():
    raw = "n;v\ncafé;1\nx;2\n".encode("latin-1")
    df = sio.load_table("a.csv", raw)
    assert list(df.columns) == ["n", "v"] and df["n"][0] == "café"


@pytest.mark.parametrize("kind", charts.CHART_TYPES)
def test_charts(kind):
    df = samples.make_sales(200)
    fig = charts.make_chart(df, kind, "region", "revenue", None, "sum")
    assert fig.data
    with pytest.raises(ValueError):
        charts.make_chart(df, kind, "nope", "revenue")


def test_samples_deterministic_and_bundled():
    assert samples.make_sales().equals(samples.make_sales())
    for label in samples.SAMPLES:
        assert len(samples.load_sample(label)) > 100


def test_chart_same_xy_rejected():
    with pytest.raises(ValueError, match="same column"):
        charts.make_chart(samples.make_sales(50), "bar", "region", "region")
