import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from components import cards, styling  # noqa: E402
from services import metrics_service as M  # noqa: E402
from services import model_service as S  # noqa: E402

ready, _ = C.system_ready()
df, info = C.summary(), C.dataset_info()
try:
    cfg = yaml.safe_load((S.CONFIG_PATH).read_text(encoding="utf-8"))
except Exception:  # noqa: BLE001
    cfg = {}
env, ag, clf = cfg.get("env", {}), cfg.get("agent", {}), cfg.get("classifier", {})

styling.breadcrumb("Models", "Image Classification", "About project")
styling.page_title("About the Project", ready, "How the models were built and evaluated.")


def section(key, title, body_html):
    with styling.card(key):
        styling.render(f'<div class="h3">{title}</div><div class="lead" style="font-size:14px">{body_html}</div>')


c1, c2 = st.columns(2)
with c1:
    section("ab_obj", "Objective",
            "Test whether reinforcement learning can improve image classification by choosing <i>where to look</i>. An agent moves and shrinks a square "
            "window over the image, and a frozen CNN classifies the window the agent settles on. Four configurations are compared on the same data: the "
            "baseline CNN on the whole image, and the CNN on regions chosen by DQN, REINFORCE and SARSA.")
with c2:
    n = info
    section("ab_data", "Intel Image Classification dataset",
            "Six scene classes: " + ", ".join(M.CLASS_LABELS) + ". The official <code>seg_train</code> folder is split 85/15 (stratified, seeded) into "
            + (f"{n['train']:,} training and {n['val']:,} validation images; " if n.get("train") else "training and validation images; ")
            + f"the labelled <code>seg_test</code> folder ({n.get('test') or '–'} images) is the untouched test set. The unlabelled <code>seg_pred</code> folder is never scored.")

c1, c2 = st.columns(2)
with c1:
    section("ab_base", "Baseline CNN",
            f"ResNet18 with a 6-way output layer, initialised from ImageNet weights ({clf.get('epochs', '–')} epochs, Adam, lr {clf.get('lr', '–')}, "
            "flip augmentation, best checkpoint by validation loss). Images are resized to 224×224 and ImageNet-normalised. The same network, frozen, "
            "scores every window inside the RL environment.")
with c2:
    section("ab_env", "RL environment",
            "A Gymnasium environment (<code>ImageRegionEnv</code>). The window starts centred at "
            f"{int(100 * env.get('start_frac', 0.7))}% of the shorter image side. Each step the frozen classifier scores the window. An episode ends on "
            f"<i>select</i>, after {env.get('max_steps', '–')} steps, or when the confidence stops improving. The window with the highest classifier "
            "confidence is kept, and the prediction is the classifier's output on it. During evaluation no label is used inside the environment.")

c1, c2 = st.columns(2)
with c1:
    section("ab_obs", "Observation space",
            "The state is the current window cropped from the image and resized to a 224×224×3 uint8 array, with no extra numeric features. "
            f"Inside the agent networks it is bilinearly down-sampled to {ag.get('obs_size', 84)}×{ag.get('obs_size', 84)} before three convolutional layers "
            "(a documented choice for CPU feasibility).")
with c2:
    section("ab_act", "Action space",
            "Six discrete actions: <b>up</b>, <b>down</b>, <b>left</b>, <b>right</b> (move by "
            f"{int(100 * env.get('move_frac', 0.1))}% of the shorter side), <b>shrink</b> (×{env.get('shrink_factor', 0.85)} around the centre, "
            f"floor {int(100 * env.get('min_frac', 0.3))}% of the side) and <b>select</b> (stop). The window is always kept inside the image.")

styling.render('<div class="h2">Algorithms</div>')
d1, d2, d3 = st.columns(3)
with d1:
    section("ab_dqn", "DQN", f"Q-network with ε-greedy exploration (ε {ag.get('eps_start', '–')} → {ag.get('eps_end', '–')}), replay buffer "
            f"({ag.get('buffer_size', '–')} transitions), target network updated every {ag.get('target_update', '–')} updates, Huber loss on the Bellman target "
            f"y = r + γ·max Q<sub>target</sub>(s′, a′), γ = {ag.get('gamma', '–')}.")
with d2:
    section("ab_rf", "REINFORCE", "Softmax policy network trained with Monte-Carlo policy gradients. Discounted returns are normalised, an entropy bonus "
            f"(β = {ag.get('entropy_coef', '–')}) keeps the policy exploring, and updates use batches of {ag.get('reinforce_batch', '–')} episodes. "
            "At test time the greedy action is taken.")
with d3:
    section("ab_sarsa", "SARSA", "Deep SARSA: the same Q-network, updated online after every transition with y = r + γ·Q(s′, a′), where a′ is the action actually "
            "taken by the ε-greedy policy. No replay buffer and no target network, which keeps it on-policy.")

styling.render('<div class="h2">Experimental methodology</div>')
with styling.card("ab_method"):
    styling.render(
        '<div class="lead" style="font-size:14px">'
        f"All three agents train for {ag.get('episodes', '–')} episodes on the training split with seed {cfg.get('seed', '–')}, on CPU. "
        f"Every {ag.get('eval_every', '–')} episodes the greedy policy is evaluated on {ag.get('val_images', '–')} validation images, and the best checkpoint "
        "(<code>*_best.pt</code>) is the one used here and in the saved test evaluation. All four configurations are then evaluated once on the same official test "
        "images with the same classifier and best-window rule. Metrics: accuracy, macro precision, macro recall, macro F1, confusion matrix, classifier calls per image, "
        "agent steps and CPU inference time.<br><br>"
        "<b>Training reward</b> (uses the true label, never shown to the agent): "
        "r = (p<sub>t</sub> − p<sub>t−1</sub>) + 0.5·(c<sub>t</sub> − c<sub>t−1</sub>) − 0.01 − 0.005·[shrink] + [select]·0.5·(2c<sub>t</sub> − 1), "
        "where p is the true-class probability and c = 1 if the prediction is correct.</div>")

styling.render('<div class="h2">Limitations</div>')
lim = []
if not df.empty and {"baseline", "dqn"}.issubset(set(df.key)):
    b = df[df.key == "baseline"].iloc[0]
    rl_best = df[df.key != "baseline"]["Accuracy"].max()
    lim.append(f"In the saved results the whole-image baseline ({b['Accuracy']:.2f}%) is more accurate than every RL configuration (best {rl_best:.2f}%) and about "
               "2–8× faster per image. The RL agents did not improve classification accuracy in this experiment.")
rf = df[df.key == "reinforce"] if not df.empty else df
sa = df[df.key == "sarsa"] if not df.empty else df
if len(rf) and len(sa) and abs(rf["Accuracy"].iloc[0] - sa["Accuracy"].iloc[0]) < 1e-9:
    lim.append(f"REINFORCE and SARSA have identical saved test metrics. Both average {rf['Avg. steps'].iloc[0]:.1f} agent step per image, which means they choose "
               "<i>select</i> immediately, so their prediction is the classifier's output on the initial centred window rather than a learned region search.")
lim += [
    "Single training run (one seed, 300 episodes per agent); no confidence intervals. Periodic validation uses only 100 images, so each step is one percentage point.",
    "The classifier was trained on whole images and is frozen, so crops are out-of-distribution for it; the reward depends entirely on this classifier.",
    "RL inference needs several classifier passes per image, so it is slower than the baseline. Inference times shown for the saved results were measured on CPU during evaluation; "
    "live timings in the Try Model page depend on your machine.",
    "The Try Model page runs the real checkpoints on one image at a time. It does not recompute the saved test metrics, and large photos are downscaled to 1024 px on the longest side.",
]
with styling.card("ab_lim"):
    styling.render('<ul class="lead" style="font-size:14px;padding-left:18px;margin:0">' + "".join(f"<li style='margin:6px 0'>{x}</li>" for x in lim) + "</ul>")
