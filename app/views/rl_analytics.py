import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402

from components import cards, charts, styling  # noqa: E402
from services import analytics_service as A  # noqa: E402
from services import metrics_service as M  # noqa: E402

ready, missing = C.system_ready()
frames = {k: v for k, v in C.rl_frames().items() if v is not None and not v.empty}
val, summ = C.validation(), C.rl_summary()

styling.breadcrumb("Models", "Image Classification", "RL analytics")
styling.page_title("Reinforcement Learning Analytics", ready, "Training logs: 300 episodes per agent, seed 42.")
if not frames:
    st.error("No RL training CSV files were found in results/logs/ (expected dqn/reinforce/sarsa_seed42_episodes.csv).")
    st.stop()

# ---- summary tiles ----
tiles = []
for _, r in summ.iterrows():
    tiles.append(f'<div class="mini"><div class="n">{cards.dot(cards.MODEL_COLORS[r["key"]])}{styling.esc(r["Algorithm"])}</div>'
                 f'<div class="v">{r["Training time (min)"]:.1f} min</div>'
                 f'<div class="l">{int(r["Episodes"])} episodes · {r["Classifier calls"]:,.0f} classifier calls · {r["Mean steps / episode"]:.2f} steps/episode</div></div>')
styling.render('<div class="mini-grid" style="grid-template-columns:repeat(3,minmax(0,1fr))">' + "".join(tiles) + "</div>")

# ---- controls ----
styling.render('<div style="height:18px"></div>')
c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
with c1:
    chosen = st.segmented_control("Algorithms", list(frames), format_func=lambda k: M.MODEL_LABELS[k], selection_mode="multi",
                                  default=list(frames), key="rl_algos")
with c2:
    window = st.slider("Smoothing window (episodes)", 1, 50, 10, key="rl_window")
sel = {k: frames[k] for k in (chosen or [])}
if not sel:
    st.info("Select at least one algorithm.")
    st.stop()


def show(fig, key):
    with styling.card(key):
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


cols = A.available_columns
r1a, r1b = st.columns(2)
with r1a:
    show(charts.lines(sel, "episode", "reward", "Episode reward (training)", window, True, "Reward"), "rl_reward")
with r1b:
    show(charts.lines(sel, "episode", "steps", "Episode length (agent steps)", window, True, "Steps"), "rl_steps")

r2a, r2b = st.columns(2)
with r2a:
    v = val[val.algo.isin(sel)]
    if v.empty:
        cards.note("No validation accuracy lines were found in results/logs/training.log.", "warn")
    else:
        show(charts.validation_lines(v), "rl_val")
        st.caption("Greedy evaluation on 100 validation images every 50 episodes (agent.val_images / eval_every in configs/config.yaml). "
                   "With 100 images each step is 1 percentage point.")
with r2b:
    eps = {k: d for k, d in sel.items() if cols(d).get("epsilon")}
    if eps:
        show(charts.lines(eps, "episode", "epsilon", "Epsilon (exploration rate)", 1, False, "Epsilon"), "rl_eps")
        skipped = [M.MODEL_LABELS[k] for k in sel if k not in eps]
        if skipped:
            st.caption(f"{', '.join(skipped)}: no epsilon schedule (not an epsilon-greedy method).")
    else:
        cards.note("Epsilon is only logged for epsilon-greedy agents (DQN, SARSA). None are selected.")

r3a, r3b = st.columns(2)
with r3a:
    lo = {k: d for k, d in sel.items() if cols(d).get("loss")}
    if lo:
        show(charts.lines(lo, "episode", "loss", "Training loss", window, True, "Loss", logy=True), "rl_loss")
        st.caption("Loss is NaN until the replay buffer has enough samples (DQN) or no update happened in that episode (REINFORCE updates every 4 episodes); those points are skipped.")
    else:
        cards.note("No training-loss column with data for the selected algorithms.")
with r3b:
    show(charts.lines(sel, "episode", "classifier_calls", "Cumulative classifier calls", 1, False, "Calls"), "rl_calls")

# ---- algorithm comparison ----
styling.render('<div class="h2">Algorithm comparison</div>')
a, b, c = st.columns(3)
s2 = summ[summ.key.isin(sel)]
colors = [cards.MODEL_COLORS[k] for k in s2["key"]]
with a:
    show(charts.simple_bars(s2["Algorithm"].tolist(), s2["Training time (min)"].tolist(), colors, "Training time (min)", ".1f"), "rl_time")
with b:
    show(charts.simple_bars(s2["Algorithm"].tolist(), (s2["Classifier calls"] / 1000).tolist(), colors, "Classifier calls (thousands)", ".0f"), "rl_cc")
with c:
    sm = C.summary()
    sm = sm[sm.key.isin(sel)]
    show(charts.simple_bars(sm["Model"].tolist(), sm["Accuracy"].tolist(), [cards.MODEL_COLORS[k] for k in sm["key"]], "Test accuracy (%)", ".2f"), "rl_acc")

with styling.card("rl_table"):
    st.markdown(cards.table_html(s2.rename(columns={"Algorithm": "Model"}), ["Model", "Episodes", "Training time (min)", "Classifier calls", "Mean steps / episode",
                                "Last-10 mean reward", "Best validation acc (%)", "Last validation acc (%)"],
                                formats={"Episodes": ",.0f", "Training time (min)": ".1f", "Classifier calls": ",.0f", "Mean steps / episode": ".2f",
                                         "Last-10 mean reward": ".3f", "Best validation acc (%)": ".0f", "Last validation acc (%)": ".0f"}), unsafe_allow_html=True)
    st.caption("Training time = elapsed_s of the last episode in each CSV. Validation accuracy comes from results/logs/training.log.")

# ---- baseline training ----
hist = A.baseline_history()
if hist is not None and not hist.empty:
    styling.render('<div class="h2">Baseline ResNet18 training</div>')
    import plotly.graph_objects as go
    h1, h2 = st.columns(2)
    for col, (cols_, title) in zip((h1, h2), [(("train_loss", "val_loss"), "Loss per epoch"), (("train_acc", "val_acc"), "Accuracy per epoch")]):
        fig = go.Figure()
        for cn, nm, colr in zip(cols_, ("Train", "Validation"), ("#4FD1A5", "#8C8C96")):
            if cn in hist:
                fig.add_scatter(x=hist["epoch"], y=hist[cn], mode="lines+markers", name=nm, line=dict(color=colr, width=2.2))
        fig.update_xaxes(title="Epoch", dtick=1)
        with col, styling.card("bl_" + title[:4]):
            st.plotly_chart(charts.style(fig, 290, title=title), width="stretch", config={"displayModeBar": False})
