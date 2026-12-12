"""Shared bootstrap + cached data loaders for all pages."""
import sys
from pathlib import Path

_APP = Path(__file__).resolve().parents[1]
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))
import bootstrap  # noqa: E402,F401

import streamlit as st  # noqa: E402

from services import analytics_service, metrics_service, model_service  # noqa: E402


@st.cache_data(show_spinner=False)
def raw_metrics():
    return metrics_service.load_raw()


@st.cache_data(show_spinner=False)
def summary():
    return metrics_service.summary_frame(raw_metrics())


@st.cache_data(show_spinner=False)
def per_class():
    return metrics_service.per_class_frame(raw_metrics())


@st.cache_data(show_spinner=False)
def confusion():
    return metrics_service.confusion_matrices(raw_metrics())


@st.cache_data(show_spinner=False)
def dataset_info():
    return metrics_service.dataset_info(raw_metrics())


@st.cache_data(show_spinner=False)
def rl_frames():
    return {k: analytics_service.load_episodes(k) for k in analytics_service.RL_KEYS}


@st.cache_data(show_spinner=False)
def validation():
    return analytics_service.load_validation()


@st.cache_data(show_spinner=False)
def rl_summary():
    return analytics_service.training_summary()


def system_ready():
    avail = model_service.availability()
    probs = metrics_service.problems()
    missing = [m for _, (ok, m) in avail.items() if not ok] + probs
    return (not missing), missing


def missing_results_notice(msgs):
    from components.cards import note
    note("<b>Some saved results are missing.</b><br>" + "<br>".join(msgs) + "<br>The pages show what is available; nothing is estimated or replaced.", "warn")
