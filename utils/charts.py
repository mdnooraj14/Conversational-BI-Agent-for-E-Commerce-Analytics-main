"""
utils/charts.py
Renders a pandas DataFrame as the appropriate Plotly chart inside Streamlit.
Chart type is chosen by the LLM (bar, line, pie, scatter, histogram, table).
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import uuid


# ── Shared Plotly theme ───────────────────────────────────────────────────────
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#e8e6df", size=13),
    margin=dict(l=40, r=20, t=40, b=40),
    colorway=[
        "#4ade80", "#60a5fa", "#f472b6", "#fb923c",
        "#a78bfa", "#34d399", "#fbbf24", "#38bdf8",
    ],
    xaxis=dict(
        gridcolor="#1e2330",
        zerolinecolor="#1e2330",
        tickfont=dict(color="#9ca3af"),
    ),
    yaxis=dict(
        gridcolor="#1e2330",
        zerolinecolor="#1e2330",
        tickfont=dict(color="#9ca3af"),
    ),
)


def _first_str_col(df: pd.DataFrame):
    """Return the name of the first string/object column, or the first column."""
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) == "string":
            return c
    return df.columns[0]


def _first_num_col(df: pd.DataFrame, exclude: str = ""):
    """Return the name of the first numeric column (optionally excluding one)."""
    for c in df.columns:
        if c != exclude and pd.api.types.is_numeric_dtype(df[c]):
            return c
    return df.columns[-1]


def render_chart(
    df: pd.DataFrame,
    chart_type: str,
    title: str,
    x_col: str | None = None,
    y_col: str | None = None,
) -> None:
    """
    Render df as chart_type using Plotly inside Streamlit.
    Falls back gracefully if columns are missing or the type is unknown.
    """
    if df is None or df.empty:
        st.info("No data returned.")
        return

    # Auto-detect columns if not provided
    if not x_col or x_col not in df.columns:
        x_col = _first_str_col(df)
    if not y_col or y_col not in df.columns:
        y_col = _first_num_col(df, exclude=x_col)

    ct = (chart_type or "table").lower().strip()

    try:
        if ct == "bar":
            fig = px.bar(df, x=x_col, y=y_col, title=title, text_auto=True)
            fig.update_traces(marker_color="#4ade80", textfont_color="#0d0f14")
            fig.update_layout(**_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        elif ct == "line":
            fig = px.line(df, x=x_col, y=y_col, title=title, markers=True)
            fig.update_traces(line_color="#4ade80", marker_color="#60a5fa")
            fig.update_layout(**_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        elif ct == "pie":
            fig = px.pie(df, names=x_col, values=y_col, title=title)
            fig.update_layout(**_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        elif ct == "scatter":
            # For scatter we want two numeric columns
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            sx = num_cols[0] if len(num_cols) > 0 else x_col
            sy = num_cols[1] if len(num_cols) > 1 else y_col
            # Optional label column
            lbl = x_col if x_col not in (sx, sy) else None
            fig = px.scatter(df, x=sx, y=sy, text=lbl, title=title)
            fig.update_traces(marker_color="#4ade80", marker_size=8)
            fig.update_layout(**_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        elif ct == "histogram":
            fig = px.histogram(df, x=x_col, title=title)
            fig.update_traces(marker_color="#4ade80")
            fig.update_layout(**_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        else:
            # table (default)
            st.dataframe(df, use_container_width=True)

    except Exception as e:
        st.warning(f"Chart render failed ({e}), showing table instead.")
        st.dataframe(df, use_container_width=True)
