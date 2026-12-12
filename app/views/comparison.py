import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402

from components import cards, charts, styling  # noqa: E402
from services import metrics_service as M  # noqa: E402

ready, missing = C.system_ready()
df = C.summary()

styling.breadcrumb("Models", "Image Classification", "Model comparison")
styling.page_title("Model Comparison", ready, "Saved results on the official 3,000-image test split.")
if missing:
    C.missing_results_notice(missing)
if df.empty:
    st.error("No saved test metrics were found in results/.")
    st.stop()

best = M.best_models(df)


def tile(r):
    flags = [m for m, who in best.items() if r["Model"] in who]
    badge = f'<span class="best">Best {len(flags)}/5</span>' if flags else ""
    return (f'<div class="mini"><div class="n">{cards.dot(cards.MODEL_COLORS[r["key"]])}{styling.esc(r["Model"])}{badge}</div>'
            f'<div class="v">{r["Accuracy"]:.2f}%</div><div class="l">accuracy · F1 {r["Macro F1"]:.2f}% · {r["ms / image"]:.0f} ms / image</div></div>')


styling.render('<div class="mini-grid">' + "".join(tile(r) for _, r in df.iterrows()) + "</div>")

top = df.loc[df["Accuracy"].idxmax()]
won = [m for m, who in best.items() if top["Model"] in who]
msg = f"<b>{styling.esc(top['Model'])}</b> has the highest accuracy"
if len(won) > 1:
    msg += f" and is also best on {', '.join(w.lower() for w in won if w != 'Accuracy')}"
msg += " in these saved results."
if top["key"] == "baseline" and len(df) > 1:
    msg += " The RL agents do not improve on the whole-image baseline here."
rl = df[df.key != "baseline"]
for g in rl.groupby(rl["Accuracy"].round(9))["Model"].apply(list):
    if len(g) > 1:
        msg += f" {' and '.join(g)} have identical saved test metrics."
styling.render('<div style="height:14px"></div>')
cards.note(msg)

styling.render('<div class="h2">Metrics</div>')
rng = [max(0, float(df[["Accuracy", "Precision", "Recall", "Macro F1"]].min().min()) - 25), 100]
specs = [("Accuracy", "Accuracy (%)", ".2f", "%"), ("Precision", "Precision, macro (%)", ".2f", "%"), ("Recall", "Recall, macro (%)", ".2f", "%"),
         ("Macro F1", "Macro F1-score (%)", ".2f", "%"), ("ms / image", "Inference time per image (ms, CPU)", ".0f", " ms")]
rows = [specs[:2], specs[2:4], specs[4:]]
for r_i, group in enumerate(rows):
    cols = st.columns(len(group) if len(group) > 1 else 2)
    for col, (c, title, fmt, suf) in zip(cols, group):
        with col, styling.card(f"cmp_{c.replace(' ', '').replace('/', '')}"):
            fig = charts.metric_bars(df, c, title, fmt, suf, rng if suf == "%" else None)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            who = " & ".join(best.get(c, []))
            styling.render(f'<div class="mc-sub">Best: <b style="color:#4FD1A5">{styling.esc(who)}</b></div>')

styling.render('<div class="h2">Comparison table</div>')
with styling.card("cmp_table"):
    cols = ["Model", "Accuracy", "Precision", "Recall", "Macro F1", "ms / image", "Total inference (min)", "Classifier calls / image", "Avg. steps"]
    st.markdown(cards.table_html(df, cols, formats={"ms / image": ".0f", "Total inference (min)": ".1f", "Classifier calls / image": ".2f", "Avg. steps": ".2f"}, best=best),
                unsafe_allow_html=True)
    st.caption("Green values mark the best result per metric. Percentages are macro-averaged over six classes; inference time is for the full CPU test run.")
    st.download_button("Download table (CSV)", df.drop(columns=["key"]).to_csv(index=False), file_name="model_comparison.csv", mime="text/csv", icon=":material/download:")
