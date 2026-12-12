"""Global CSS (dark computer-vision dashboard look), sidebar and small HTML helpers."""
from __future__ import annotations

import html as _html
import re
from contextlib import contextmanager
from typing import Iterator

import streamlit as st

APP_NAME = "Image Classification Lab"
APP_VERSION = "v1.0 · ECE 2026"

LOGO_SVG = (
    '<svg width="34" height="34" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="1" y="1" width="32" height="32" rx="9" fill="#101014" stroke="#2B2B31"/>'
    '<path d="M9 14V11a2 2 0 0 1 2-2h3M25 14V11a2 2 0 0 0-2-2h-3M9 20v3a2 2 0 0 0 2 2h3M25 20v3a2 2 0 0 1-2 2h-3" '
    'fill="none" stroke="#4FD1A5" stroke-width="1.8" stroke-linecap="round"/>'
    '<circle cx="17" cy="17" r="3.2" fill="#4FD1A5"/></svg>'
)

CSS = """
:root{
  --bg:#0E0E10; --side:#070708; --card:#141416; --card2:#1A1A1D; --line:#26262B; --line2:#1D1D21;
  --text:#F4F4F5; --muted:#8C8C96; --dim:#62626B; --green:#4FD1A5; --green-bg:#6EE7B7;
  --r:12px; --r-sm:10px; --gap:16px; --btn-h:40px;
  --blue:#60A5FA; --purple:#C084FC; --orange:#FB923C; --red:#F87171;
  --font:"Inter","Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,"Helvetica Neue",Arial,sans-serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--text);font-family:var(--font)}
/* Text font is inherited from .stApp. Never use a universal font-family rule here: it also hits Streamlit's
   Material Symbols icon spans and turns the icon ligatures (e.g. "deployed_code") into literal text. */
[data-testid="stIconMaterial"]{font-family:"Material Symbols Rounded"!important;font-feature-settings:"liga"!important;
  font-style:normal;font-weight:400;letter-spacing:normal;text-transform:none;white-space:nowrap;overflow:hidden;
  flex:0 0 20px;width:20px;height:20px;font-size:20px!important;line-height:20px!important;display:inline-flex;align-items:center;justify-content:center}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer{display:none!important}
[data-testid="stMainBlockContainer"], .block-container{max-width:1500px!important;padding:26px 40px 64px 40px!important}
h1,h2,h3,h4{color:var(--text);letter-spacing:-0.01em}
a{color:var(--green)}
::-webkit-scrollbar{width:10px;height:10px}::-webkit-scrollbar-thumb{background:#2A2A30;border-radius:8px}::-webkit-scrollbar-track{background:transparent}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:var(--side)!important;border-right:1px solid var(--line2)}
section[data-testid="stSidebar"] > div{background:var(--side)!important}
[data-testid="stSidebarNav"]{display:none!important}
[data-testid="stSidebarHeader"]{display:none!important}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:18px 12px 12px 12px}
@media (min-width: 900px){
  section[data-testid="stSidebar"]{min-width:244px!important;width:244px!important;max-width:244px!important;transform:none!important;visibility:visible!important}
  [data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], [data-testid="stSidebarResizeHandle"]{display:none!important}
}
.brand{display:flex;gap:12px;align-items:center;padding:4px 8px 20px 8px}
.brand b{display:block;font-size:15px;font-weight:600;color:var(--text);line-height:1.15}
.brand span{display:block;font-size:12px;color:var(--muted);margin-top:3px}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a, section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]{
  border-radius:var(--r-sm);padding:0 12px;color:#B4B4BC;font-size:14px;font-weight:500;border:1px solid transparent}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover, section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover{background:#121214;color:#fff}
section[data-testid="stSidebar"] a[aria-current="page"], section[data-testid="stSidebar"] a[data-active="true"]{background:#1C1C20!important;color:#fff!important;border-color:#2A2A30!important;box-shadow:inset 3px 0 0 var(--green)}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]{display:flex!important;flex-direction:row;flex-wrap:nowrap;align-items:center;gap:12px;width:100%;height:40px;min-height:40px;box-sizing:border-box}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"]{color:#9A9AA4}
section[data-testid="stSidebar"] a[aria-current="page"] [data-testid="stIconMaterial"], section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover [data-testid="stIconMaterial"]{color:var(--green)}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] > :not([data-testid="stIconMaterial"]){flex:1 1 auto;min-width:0}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p{font-size:14px;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;line-height:1.2}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.25rem}
.side-foot{position:fixed;bottom:16px;left:0;width:244px;padding:12px 20px;border-top:1px solid var(--line2);background:var(--side)}
.side-foot b{display:block;font-size:13px;font-weight:600;color:var(--text)}
.side-foot span{display:block;font-size:12px;color:var(--muted);margin-top:2px}
.side-ok{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);margin-right:7px}

/* ---------- page header ---------- */
.crumbs{display:flex;gap:10px;align-items:center;font-size:13px;color:var(--muted);margin-bottom:22px}
.crumbs .sep{color:var(--dim)}.crumbs .cur{color:var(--text);font-weight:500}
.title-row{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:22px}
.title-row h1{margin:0;font-size:30px;font-weight:600;line-height:1.15}
.ready{display:inline-block;background:var(--green-bg);color:#052e1d;font-weight:600;font-size:12px;padding:3px 11px;border-radius:999px}
.warn{display:inline-block;background:#FDE68A;color:#3b2a00;font-weight:600;font-size:12px;padding:3px 11px;border-radius:999px}
.title-row .sub{color:var(--muted);font-size:13px}
.h2{font-size:22px;font-weight:600;margin:34px 0 14px 0;color:var(--text)}
.h3{font-size:15px;font-weight:600;margin:0 0 12px 0;color:var(--text)}
.lead{color:#B9B9C1;font-size:14.5px;line-height:1.65;max-width:900px}
.muted{color:var(--muted)}

/* ---------- cards ---------- */
[class*="st-key-card_"]{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:20px 22px!important}
[class*="st-key-card_"] [data-testid="stVerticalBlock"]{gap:.7rem}
.mc-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:var(--gap)}
.mc{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:18px 20px 18px 20px;min-height:132px}
.mc-h{display:flex;align-items:center;gap:8px;color:#C9C9D0;font-size:13.5px}
.info{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;border:1px solid #55555D;color:#8C8C96;font-size:10px;font-style:normal;cursor:help}
.mc-v{font-size:34px;font-weight:600;margin:12px 0 10px 0;letter-spacing:-0.02em;line-height:1}
.mc-v small{font-size:15px;font-weight:500;color:var(--muted);margin-left:6px;letter-spacing:0}
.mc-bar{height:7px;background:#2A2A2F;border-radius:6px;overflow:hidden}.mc-bar b{display:block;height:100%;background:var(--green-bg);border-radius:6px}
.mc-sub{color:var(--muted);font-size:12.5px;margin-top:2px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{background:#1F1F23;border:1px solid #2A2A30;color:#B4B4BC;border-radius:7px;padding:3px 9px;font-size:12px}
.mini-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:var(--gap)}
.mini{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px}
.mini .n{display:flex;align-items:center;gap:8px;font-weight:600;font-size:14px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%}
.mini .v{font-size:26px;font-weight:600;margin:10px 0 2px 0;letter-spacing:-0.02em}
.mini .l{color:var(--muted);font-size:12.5px}
.best{display:inline-block;background:rgba(79,209,165,.14);color:var(--green);border:1px solid rgba(79,209,165,.35);font-size:11px;font-weight:600;border-radius:6px;padding:1px 7px;margin-left:8px}
.note{background:#17171A;border:1px solid var(--line);border-left:3px solid var(--green);border-radius:var(--r-sm);padding:12px 16px;color:#C3C3CB;font-size:13.5px;line-height:1.6}
.note.warnbox{border-left-color:#FBBF24}
.note.err{border-left-color:var(--red)}

/* ---------- tables ---------- */
.tbl{width:100%;border-collapse:collapse;font-size:13.5px}
.tbl th{color:var(--muted);font-weight:500;text-align:left;padding:10px 12px;border-bottom:1px solid var(--line)}
.tbl td{padding:12px;border-bottom:1px solid var(--line2);color:#E4E4E7}
.tbl tr:last-child td{border-bottom:none}
.tbl td.num,.tbl th.num{text-align:right;font-variant-numeric:tabular-nums}
.tbl td.top{color:var(--green);font-weight:600}
.tblwrap{overflow-x:auto}

/* ---------- try model ---------- */
.canvas{background:radial-gradient(120% 90% at 50% 0%,#141417 0%,#0A0A0B 70%);border:1px dashed #30303A;border-radius:var(--r);min-height:420px;display:flex;align-items:center;justify-content:center;color:var(--muted);text-align:center;padding:32px;font-size:14px;line-height:1.7}
.canvas .ico{width:64px;height:64px;border-radius:50%;margin:0 auto 18px auto;display:flex;align-items:center;justify-content:center;background:#17171A;border:1px solid #2A2A30;color:#6B6B76}
.canvas b{color:#ECECEF;font-weight:600;font-size:18px;display:block;margin-bottom:6px}
.canvas span.hint{display:block;color:var(--muted);max-width:420px;margin:0 auto}
.canvas .cls{display:flex;gap:6px;justify-content:center;flex-wrap:wrap;margin-top:16px}
.res-label{color:var(--muted);font-size:13px;margin-bottom:6px}
.res-big{font-size:30px;font-weight:600;letter-spacing:-0.02em;line-height:1.1}
.res-conf{display:flex;justify-content:space-between;align-items:baseline}
.res-conf .v{font-size:26px;font-weight:600}
.slider{height:5px;background:#2A2A2F;border-radius:6px;position:relative;margin:12px 0 4px 0}
.slider b{position:absolute;left:0;top:0;height:100%;background:#fff;border-radius:6px}
.slider i{position:absolute;top:-6px;width:16px;height:16px;border-radius:50%;background:#fff;border:2px solid #111;margin-left:-8px}
.prob{display:grid;grid-template-columns:92px 1fr 54px;gap:10px;align-items:center;margin:9px 0;font-size:13px;color:#D4D4D8}
.prob .bar{height:8px;background:#26262B;border-radius:6px;overflow:hidden}.prob .bar b{display:block;height:100%;border-radius:6px;background:#52525B}
.prob.top .bar b{background:var(--green-bg)}.prob.top{color:#fff;font-weight:600}
.prob span:last-child{text-align:right;font-variant-numeric:tabular-nums}
.kv{display:flex;justify-content:space-between;gap:12px;font-size:13.5px;padding:7px 0;border-bottom:1px solid var(--line2)}
.kv:last-child{border-bottom:none}.kv span:first-child{color:var(--muted)}.kv span:last-child{color:#F0F0F2;text-align:right;font-variant-numeric:tabular-nums}
.acts{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.cap{color:var(--muted);font-size:12.5px;margin:6px 0 0 2px}
.mcard-t{display:flex;align-items:center;gap:9px;font-weight:600;font-size:15px;min-height:24px}
.mcard-d{color:var(--muted);font-size:13px;line-height:1.55;margin:10px 0 0 0;min-height:60px}
.mcard-m{margin-top:14px;padding-top:14px;border-top:1px solid var(--line2)}
.mcard-m .big{font-size:26px;font-weight:600;letter-spacing:-0.02em;line-height:1.1}
.mcard-m .mc-sub{margin-top:4px}
[class*="st-key-card_model_"] .stButton{margin-top:6px}
.st-key-mcards [data-testid="stHorizontalBlock"]{align-items:stretch;flex-wrap:wrap;gap:var(--gap)}
.st-key-mcards [data-testid="stColumn"]{flex:1 1 220px!important;min-width:220px!important;width:auto!important}
.st-key-mcards [data-testid="stColumn"] > div, .st-key-mcards [data-testid="stColumn"] [data-testid="stVerticalBlock"]{height:100%}

/* ---------- upload toolbar (Try Model) ---------- */
.st-key-tb_row [data-testid="stHorizontalBlock"]{flex-wrap:wrap;align-items:center;gap:10px}
.st-key-tb_row [data-testid="stColumn"]{flex:0 0 auto!important;width:auto!important;min-width:0!important}
.st-key-tb_row [data-testid="stColumn"]:first-child{flex:1 1 280px!important;min-width:240px!important}
.st-key-tb_row .stButton, .st-key-tb_row .stDownloadButton{width:auto}
.st-key-tb_row .stButton > button, .st-key-tb_row .stDownloadButton > button{padding:0 16px;width:auto;min-width:104px}
.st-key-tb_row{margin-bottom:6px}

/* ---------- page-level links styled as buttons ---------- */
[data-testid="stMainBlockContainer"] a[data-testid="stPageLink-NavLink"]{display:flex;align-items:center;justify-content:center;gap:8px;height:var(--btn-h);padding:0 16px;
  background:#1A1A1D;border:1px solid #2C2C32;border-radius:var(--r-sm);color:#F4F4F5;font-size:14px;font-weight:500;white-space:nowrap;text-decoration:none}
[data-testid="stMainBlockContainer"] a[data-testid="stPageLink-NavLink"]:hover{background:#222226;border-color:#3A3A41}
[data-testid="stMainBlockContainer"] a[data-testid="stPageLink-NavLink"] p{margin:0;font-size:14px;white-space:nowrap}

/* ---------- widgets ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"]{
  min-height:var(--btn-h);height:var(--btn-h);padding:0 16px;border-radius:var(--r-sm);font-size:14px;font-weight:500;line-height:1;white-space:nowrap}
.stButton > button p, .stDownloadButton > button p, [data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-primary"] p{white-space:nowrap;overflow:visible;text-overflow:clip;margin:0;font-size:14px}
.stButton > button, .stDownloadButton > button, [data-testid="stBaseButton-secondary"]{background:#1A1A1D;color:#F4F4F5;border:1px solid #2C2C32}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stBaseButton-secondary"]:hover{background:#222226;border-color:#3A3A41;color:#fff}
[data-testid="stBaseButton-primary"]{background:var(--green-bg)!important;color:#052e1d!important;border:none!important;border-radius:var(--r-sm);font-weight:600}
[data-testid="stBaseButton-primary"]:hover{background:#86F0C6!important}
[data-testid="stBaseButton-primary"]:disabled{opacity:.45}
[data-testid="stFileUploaderDropzone"]{background:#101012;border:1px dashed #34343A;border-radius:var(--r);padding:14px 18px}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--green)}
[data-testid="stImage"] img{border-radius:var(--r-sm)}
[data-testid="stPlotlyChart"]{background:transparent}
[data-testid="stSegmentedControl"] button, [data-testid="stBaseButton-pills"], [data-testid="stBaseButton-segmented_control"]{border-radius:9px}
[data-testid="stTabs"] [role="tablist"]{border-bottom:1px solid var(--line)}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:var(--r)}
[data-testid="stAlert"]{border-radius:var(--r-sm)}
[data-testid="stSpinner"]{color:#C9C9D0}
label[data-testid="stWidgetLabel"] p{color:#B4B4BC;font-size:13px}

/* ---------- responsive ---------- */
@media (max-width: 1200px){.mc-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.mini-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width: 899px){
  [data-testid="stMainBlockContainer"], .block-container{padding:18px 16px 48px 16px!important}
  .mc-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.title-row h1{font-size:24px}.side-foot{display:none}
}
@media (max-width: 560px){.mc-grid,.mini-grid{grid-template-columns:1fr}.canvas{min-height:300px;padding:24px 16px}}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def esc(x: object) -> str:
    return _html.escape(str(x))


def render(markup: str) -> None:
    """Render raw HTML. Indentation/newlines are removed so Markdown never treats it as a code block."""
    st.markdown(re.sub(r"\n\s*", "", markup), unsafe_allow_html=True)


@contextmanager
def card(key: str) -> Iterator[None]:
    with st.container(key=f"card_{key}"):
        yield


def sidebar(pages: list, ready: bool) -> None:
    with st.sidebar:
        render(f'<div class="brand">{LOGO_SVG}<div><b>{APP_NAME}</b><span>{APP_VERSION}</span></div></div>')
        for p in pages:
            st.page_link(p)
        state = "All models ready" if ready else "Setup incomplete"
        render(f'<div class="side-foot"><b><i class="side-ok" style="background:{"#4FD1A5" if ready else "#FBBF24"}"></i>{state}</b>'
               f'<span>Deep RL for image classification · CPU</span></div>')


def breadcrumb(*parts: str) -> None:
    items = []
    for i, p in enumerate(parts):
        cls = "cur" if i == len(parts) - 1 else ""
        items.append(f'<span class="{cls}">{esc(p)}</span>')
    render('<div class="crumbs">' + '<span class="sep">&gt;</span>'.join(items) + "</div>")


def page_title(title: str, ready: bool | None = None, status_text: str = "", sub: str = "") -> None:
    badge = ""
    if ready is not None:
        badge = f'<span class="{"ready" if ready else "warn"}">{"Ready" if ready else "Attention"}</span><span class="sub">{esc(status_text)}</span>'
    elif sub:
        badge = f'<span class="sub">{esc(sub)}</span>'
    render(f'<div class="title-row"><h1>{esc(title)}</h1>{badge}</div>')
