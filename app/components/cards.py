"""HTML builders for metric cards, tables, probability bars and key/value lists."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from components.styling import esc, render

MODEL_COLORS = {"baseline": "#4FD1A5", "dqn": "#60A5FA", "reinforce": "#C084FC", "sarsa": "#FB923C"}


def metric_card(label: str, value: str, unit: str = "", bar: Optional[float] = None, sub: str = "", tip: str = "") -> str:
    info = f'<i class="info" title="{esc(tip)}">?</i>' if tip else ""
    u = f"<small>{esc(unit)}</small>" if unit else ""
    b = f'<div class="mc-bar"><b style="width:{max(0, min(100, bar)):.1f}%"></b></div>' if bar is not None else ""
    s = f'<div class="mc-sub">{sub}</div>' if sub else ""
    return f'<div class="mc"><div class="mc-h"><span>{esc(label)}</span>{info}</div><div class="mc-v">{esc(value)}{u}</div>{b}{s}</div>'


def metric_grid(cards: Iterable[str]) -> None:
    render('<div class="mc-grid">' + "".join(cards) + "</div>")


def chips(items: Iterable[str]) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip">{esc(i)}</span>' for i in items) + "</div>"


def note(text: str, kind: str = "") -> None:
    cls = {"warn": " warnbox", "err": " err"}.get(kind, "")
    render(f'<div class="note{cls}">{text}</div>')


def prob_rows(probs: Dict[str, float]) -> str:
    items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    out = []
    for i, (c, p) in enumerate(items):
        out.append(f'<div class="prob{" top" if i == 0 else ""}"><span>{esc(c.title())}</span>'
                   f'<div class="bar"><b style="width:{100 * p:.1f}%"></b></div><span>{100 * p:.1f}%</span></div>')
    return "".join(out)


def kv_rows(rows: Sequence[tuple]) -> str:
    return "".join(f'<div class="kv"><span>{esc(k)}</span><span>{v}</span></div>' for k, v in rows)


def action_chips(actions: Sequence[str]) -> str:
    return '<div class="acts">' + "".join(f'<span class="chip">{i + 1}. {esc(a)}</span>' for i, a in enumerate(actions)) + "</div>"


def dot(color: str) -> str:
    return f'<span class="dot" style="background:{color}"></span>'


def table_html(df: pd.DataFrame, columns: List[str], formats: Optional[Dict[str, str]] = None,
               best: Optional[Dict[str, Sequence[str]]] = None, model_col: str = "Model", color_key: str = "key") -> str:
    """Compact dark table. `best` maps column -> list of model names to highlight as best."""
    formats = formats or {}
    best = best or {}
    head = "".join(f'<th class="{"" if c == model_col or c == "Class" else "num"}">{esc(c)}</th>' for c in columns)
    body = []
    for _, r in df.iterrows():
        tds = []
        for c in columns:
            v = r[c]
            if c == model_col:
                col = MODEL_COLORS.get(r[color_key], "#888") if color_key in r else "#888"
                tds.append(f'<td>{dot(col)}&nbsp;&nbsp;{esc(v)}</td>')
            elif c == "Class" or isinstance(v, str):
                tds.append(f"<td>{esc(v)}</td>")
            else:
                txt = "–" if pd.isna(v) else format(v, formats.get(c, ",.2f"))
                top = " top" if r.get(model_col) in best.get(c, ()) else ""
                tds.append(f'<td class="num{top}">{txt}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
