import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402

from components import cards, charts, styling  # noqa: E402
from services import metrics_service as M  # noqa: E402

ready, missing = C.system_ready()
pc = C.per_class()
cms = C.confusion()

styling.breadcrumb("Models", "Image Classification", "Class performance")
styling.page_title("Class Performance", ready, "Per-class precision, recall and F1 on the official test split.")
if missing:
    C.missing_results_notice(missing)
if pc.empty:
    st.error("No per-class results were found in the saved metrics files.")
    st.stop()

styling.render('<div class="h2" style="margin-top:6px">Class-wise metrics</div>')
tabs = st.tabs(["F1-score", "Precision", "Recall"])
for tab, metric in zip(tabs, ["F1", "Precision", "Recall"]):
    with tab, styling.card(f"cls_{metric}"):
        st.plotly_chart(charts.class_bars(pc, metric), width="stretch", config={"displayModeBar": False})

styling.render('<div class="h2">Class-wise table</div>')
with styling.card("cls_table"):
    models = list(dict.fromkeys(pc["Model"]))
    choice = st.segmented_control("Model", ["All models"] + models, default="All models", label_visibility="collapsed", key="cls_table_model")
    view = pc if choice in (None, "All models") else pc[pc.Model == choice]
    st.markdown(cards.table_html(view, ["Model", "Class", "Precision", "Recall", "F1", "Support"],
                                 formats={"Precision": ".2f", "Recall": ".2f", "F1": ".2f", "Support": ",.0f"}), unsafe_allow_html=True)
    st.caption("Precision, recall and F1 in %. Support = number of test images of that class.")

styling.render('<div class="h2">Confusion matrices</div>')
norm = st.toggle("Show row-normalised percentages", value=False, key="cm_norm")
keys = [k for k in M.MODEL_ORDER if k in cms]
labels = M.CLASS_LABELS
for i in range(0, len(keys), 2):
    cols = st.columns(2)
    for col, k in zip(cols, keys[i:i + 2]):
        with col, styling.card(f"cm_{k}"):
            st.plotly_chart(charts.confusion(cms[k], labels, M.MODEL_LABELS[k], norm), width="stretch", config={"displayModeBar": False})
