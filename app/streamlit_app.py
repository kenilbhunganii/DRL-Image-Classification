"""Image Classification Lab: Streamlit frontend for the DRL image-classification project.

Run from the project root:   streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

_APP = Path(__file__).resolve().parent
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))
import bootstrap  # noqa: E402,F401  (adds the project root so the existing backend packages import)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Image Classification Lab", page_icon="🔭", layout="wide", initial_sidebar_state="expanded")

from components import styling  # noqa: E402
from services import metrics_service, model_service  # noqa: E402

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/deployed_code:", url_path="overview", default=True),
    st.Page("views/try_model.py", title="Try Model", icon=":material/image_search:", url_path="try-model"),
    st.Page("views/comparison.py", title="Model Comparison", icon=":material/compare_arrows:", url_path="model-comparison"),
    st.Page("views/class_performance.py", title="Class Performance", icon=":material/bar_chart:", url_path="class-performance"),
    st.Page("views/rl_analytics.py", title="RL Analytics", icon=":material/monitoring:", url_path="rl-analytics"),
    st.Page("views/about.py", title="About Project", icon=":material/menu_book:", url_path="about"),
]

styling.inject_css()
avail = model_service.availability()
ready = all(ok for ok, _ in avail.values()) and not metrics_service.problems()
styling.sidebar(PAGES, ready)
st.navigation(PAGES, position="hidden").run()
