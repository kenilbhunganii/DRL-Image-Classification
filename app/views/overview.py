import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402

from components import cards, styling  # noqa: E402
from services import metrics_service as M  # noqa: E402
from services import model_service as S  # noqa: E402

ready, missing = C.system_ready()
df, info = C.summary(), C.dataset_info()

styling.breadcrumb("Models", "Image Classification")
c1, c2 = st.columns([5, 2], vertical_alignment="center")
with c1:
    styling.page_title("Image Classification Models", ready,
                       "Everything is ready to be used." if ready else "Some checkpoints or result files are missing.")
with c2:
    b1, b2 = st.columns(2)
    b1.page_link("views/comparison.py", label="Compare", icon=":material/compare_arrows:", width="stretch")
    b2.page_link("views/try_model.py", label="Try model", icon=":material/play_arrow:", width="stretch")

if missing:
    C.missing_results_notice(missing)

if df.empty:
    st.error("No saved test metrics were found in results/. Run the evaluation scripts first (see README).")
    st.stop()

# ---- model selector drives the five cards (the selection widget sits below, state is kept in session_state) ----
keys = [k for k in S.MODEL_ORDER if k in set(df["key"])]
if st.session_state.get("overview_model") not in keys:
    st.session_state["overview_model"] = keys[0]
sel = st.session_state["overview_model"]
row = df[df.key == sel].iloc[0]
raw = C.raw_metrics()[sel]
fps = 1000.0 / row["ms / image"] if row["ms / image"] else None
classes = list(M.CLASS_LABELS)
n_images = info.get("total") or info.get("test")

cards.metric_grid([
    cards.metric_card("Model Accuracy", f"{row['Accuracy']:.1f}", "%", row["Accuracy"], f"{S.model_label(sel)} · official test split",
                      "Share of correctly classified images on the labelled Intel test set."),
    cards.metric_card("Macro F1 Score", f"{row['Macro F1']:.1f}", "%", row["Macro F1"], f"Precision {row['Precision']:.1f}% · Recall {row['Recall']:.1f}%",
                      "Unweighted mean of the six per-class F1 scores."),
    cards.metric_card("Inference Speed", f"{fps:.1f}" if fps else "–", "img/s", None,
                      f"{row['ms / image']:.0f} ms per image · {row['Classifier calls / image']:.1f} classifier calls",
                      "Measured during the saved CPU test evaluation (3,000 images). Live single-image timing on your PC will differ."),
    cards.metric_card("Number of Classes", str(len(classes)), "", None, cards.chips(classes[:3] + ["+3"]), "Intel Image Classification categories."),
    cards.metric_card("Dataset Images", f"{n_images:,}" if n_images else "–", "", None,
                      (f"train {info['train']:,} · val {info['val']:,} · test {info['test']:,}" if info.get("train") else f"test {info.get('test', 0):,}"),
                      "Split sizes recorded in results/logs/training.log."),
])

# ---- selection ----
styling.render('<div class="h2">Model selection</div>')
st.segmented_control("Model", keys, format_func=S.model_label, key="overview_model", label_visibility="collapsed", required=True)

best = M.best_models(df)
tiles = []
for _, r in df.iterrows():
    badge = '<span class="best">Best</span>' if r["Model"] in best.get("Accuracy", []) else ""
    tiles.append(f'<div class="mini"><div class="n">{cards.dot(cards.MODEL_COLORS[r["key"]])}{styling.esc(r["Model"])}{badge}</div>'
                 f'<div class="v">{r["Accuracy"]:.1f}%</div><div class="l">accuracy · {r["ms / image"]:.0f} ms / image</div></div>')
styling.render('<div class="mini-grid" style="margin-top:6px">' + "".join(tiles) + "</div>")

# ---- comparison table ----
styling.render('<div class="h2">Model comparison</div>')
with styling.card("overview_table"):
    st.markdown(cards.table_html(
        df, ["Model", "Accuracy", "Precision", "Recall", "Macro F1", "ms / image", "Total inference (min)", "Classifier calls / image"],
        formats={"Accuracy": ".2f", "Precision": ".2f", "Recall": ".2f", "Macro F1": ".2f", "ms / image": ".0f",
                 "Total inference (min)": ".1f", "Classifier calls / image": ".2f"}, best=best), unsafe_allow_html=True)
    st.caption("Accuracy, precision, recall and F1 are in %, macro-averaged over the six classes. Values are read from results/*/test_metrics.json "
               "(official 3,000-image test split). Inference time was measured on CPU during that evaluation.")

# ---- project + dataset ----
styling.render('<div class="h2">About this project</div>')
l, r = st.columns([3, 2])
with l, styling.card("overview_about"):
    styling.render('<div class="h3">Deep Reinforcement Learning for Improving Image Classification Accuracy</div>'
                   '<div class="lead">A ResNet18 classifier is compared with three reinforcement-learning agents that look at an image through a '
                   'movable, shrinkable square window. The agent chooses where to look; the frozen ResNet18 then classifies the best window it found. '
                   'DQN, REINFORCE and SARSA are trained on the same environment and evaluated on the same official test split as the baseline.</div>')
with r, styling.card("overview_data"):
    styling.render('<div class="h3">Intel Image Classification</div>')
    styling.render(cards.chips(classes))
    sup = info.get("class_support") or {}
    if sup:
        styling.render('<div style="height:10px"></div>' + cards.kv_rows([(c, f"{n:,} test images") for c, n in sup.items()]))

# ---- model cards with deep links ----
styling.render('<div class="h2">Try a model</div>')
with st.container(key="mcards"):
    cols = st.columns(4)
    for col, k in zip(cols, S.MODEL_ORDER):
        spec = S.MODEL_SPECS[k]
        with col, styling.card(f"model_{k}"):
            acc = f"{df[df.key == k].Accuracy.iloc[0]:.1f}%" if k in set(df.key) else "–"
            styling.render(f'<div class="mcard-t">{cards.dot(cards.MODEL_COLORS[k])}{styling.esc(spec.label)}</div>'
                           f'<div class="mcard-d">{styling.esc(spec.description)}</div>'
                           f'<div class="mcard-m"><div class="big">{acc}</div><div class="mc-sub">test accuracy</div></div>')
            if st.button("Use this model", key=f"use_{k}", width="stretch"):
                st.session_state["try_model_select"] = k
                st.switch_page("views/try_model.py")
