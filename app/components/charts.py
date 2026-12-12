"""Plotly figures with a shared dark style."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from components.cards import MODEL_COLORS

TEXT = "#A1A1AA"
GRID = "#242429"
FONT = 'Inter, "Segoe UI", system-ui, sans-serif'
LABEL_COLORS = {"Baseline ResNet18": MODEL_COLORS["baseline"], "DQN": MODEL_COLORS["dqn"],
                "REINFORCE": MODEL_COLORS["reinforce"], "SARSA": MODEL_COLORS["sarsa"]}


def style(fig: go.Figure, height: int = 330, legend: bool = True, title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=12), margin=dict(l=8, r=8, t=44 if title else 14, b=8),
        title=dict(text=title, font=dict(size=14, color="#F4F4F5"), x=0.0, xanchor="left") if title else None,
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1B1B1E", bordercolor="#2C2C32", font=dict(color="#F4F4F5")),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def metric_bars(df: pd.DataFrame, col: str, title: str, fmt: str = ".2f", suffix: str = "",
                yrange: Optional[Sequence[float]] = None) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=df["Model"], y=df[col], marker=dict(color=[LABEL_COLORS.get(m, "#888") for m in df["Model"]], line=dict(width=0)),
        text=[f"{v:{fmt}}{suffix}" for v in df[col]], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>" + col + ": %{y:" + fmt + "}" + suffix + "<extra></extra>"))
    fig.update_layout(bargap=0.45)
    if yrange:
        fig.update_yaxes(range=list(yrange))
    return style(fig, 300, legend=False, title=title)


def class_bars(pc: pd.DataFrame, metric: str) -> go.Figure:
    fig = go.Figure()
    for model, g in pc.groupby("Model", sort=False):
        fig.add_bar(x=g["Class"], y=g[metric], name=model, marker_color=LABEL_COLORS.get(model, "#888"),
                    hovertemplate="%{x}<br>" + model + ": %{y:.2f}%<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06)
    lo = max(0, float(pc[metric].min()) - 8)
    fig.update_yaxes(range=[lo, 100], ticksuffix="%")
    return style(fig, 380)


def confusion(cm: Sequence[Sequence[float]], labels: Sequence[str], title: str, normalise: bool) -> go.Figure:
    a = np.asarray(cm, dtype=float)
    z = a / a.sum(axis=1, keepdims=True) * 100 if normalise else a
    text = [[f"{v:.0f}%" if normalise else f"{int(v)}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(labels), y=list(labels), text=text, texttemplate="%{text}", textfont=dict(size=11),
        colorscale=[[0, "#121214"], [0.25, "#12372C"], [1, "#4FD1A5"]], showscale=False, xgap=2, ygap=2,
        hovertemplate="True %{y}<br>Predicted %{x}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="True", showgrid=False)
    fig.update_xaxes(title="Predicted", showgrid=False, side="bottom")
    return style(fig, 360, legend=False, title=title)


def rolling(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=max(1, w // 4)).mean()


def lines(frames: Dict[str, pd.DataFrame], x: str, y: str, title: str, window: int = 1, raw_faint: bool = False,
          ytitle: str = "", height: int = 320, logy: bool = False) -> go.Figure:
    fig = go.Figure()
    for key, df in frames.items():
        if df is None or y not in df or df[y].notna().sum() == 0:
            continue
        col = MODEL_COLORS.get(key, "#888")
        name = {"dqn": "DQN", "reinforce": "REINFORCE", "sarsa": "SARSA"}.get(key, key)
        d = df[[x, y]].dropna()
        if raw_faint and window > 1:
            fig.add_scatter(x=d[x], y=d[y], mode="lines", line=dict(color=col, width=1), opacity=0.22, showlegend=False, hoverinfo="skip")
        yy = rolling(d[y], window) if window > 1 else d[y]
        fig.add_scatter(x=d[x], y=yy, mode="lines", name=name, line=dict(color=col, width=2.2),
                        hovertemplate=name + "<br>%{x}: %{y:.3f}<extra></extra>")
    fig.update_xaxes(title=x.replace("_", " ").title())
    fig.update_yaxes(title=ytitle, type="log" if logy else "linear")
    return style(fig, height, title=title)


def validation_lines(val: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for key, g in val.groupby("algo"):
        name = {"dqn": "DQN", "reinforce": "REINFORCE", "sarsa": "SARSA"}.get(key, key)
        fig.add_scatter(x=g["episode"], y=g["val_acc"], mode="lines+markers", name=name,
                        line=dict(color=MODEL_COLORS.get(key, "#888"), width=2.2), marker=dict(size=7),
                        hovertemplate=name + "<br>episode %{x}: %{y:.0f}%<extra></extra>")
    fig.update_yaxes(title="Validation accuracy (%)", ticksuffix="%")
    fig.update_xaxes(title="Episode", dtick=50)
    return style(fig, 320, title="Validation accuracy during training")


def simple_bars(labels: List[str], values: List[float], colors: List[str], title: str, fmt: str = ".1f", suffix: str = "") -> go.Figure:
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=[f"{v:{fmt}}{suffix}" for v in values],
                           textposition="outside", cliponaxis=False))
    fig.update_layout(bargap=0.5)
    return style(fig, 290, legend=False, title=title)
