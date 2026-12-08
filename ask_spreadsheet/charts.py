"""Quick charts with plotly (no LLM needed)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CHART_TYPES = ("bar", "line", "scatter", "histogram", "box", "pie")
AGGS = ("sum", "mean", "median", "count", "max", "min")


def make_chart(
    df: pd.DataFrame, kind: str, x: str, y: str | None = None, color: str | None = None, agg: str = "sum"
) -> go.Figure:
    if kind not in CHART_TYPES:
        raise ValueError(f"Unknown chart type: {kind}")
    if x not in df.columns or (y and y not in df.columns) or (color and color not in df.columns):
        raise ValueError("Chosen column not found in the data.")
    color = color or None
    if y is not None and x == y and kind not in ("histogram", "box"):
        raise ValueError("X and Y are the same column; pick different columns.")
    if kind == "histogram":
        return px.histogram(df, x=x, color=color)
    if kind == "box":
        return px.box(df, x=color, y=x) if color else px.box(df, y=x)
    if y is None and kind != "pie":
        raise ValueError("Pick a y column for this chart type.")
    if kind == "scatter":
        return px.scatter(df, x=x, y=y, color=color)
    if kind in ("bar", "line", "pie"):
        keys = [x] + ([color] if color else [])
        if kind == "pie" or agg == "count" or y is None:
            g = df.groupby(keys, dropna=False).size().reset_index(name="count")
            val = "count"
        else:
            g = df.groupby(keys, dropna=False)[y].agg(agg).reset_index()
            val = y
        if kind == "pie":
            return px.pie(g, names=x, values=val)
        g = g.sort_values(x)
        return px.bar(g, x=x, y=val, color=color) if kind == "bar" else px.line(g, x=x, y=val, color=color)
    raise ValueError(kind)


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    return px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
