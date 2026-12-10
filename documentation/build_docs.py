"""Generate Project_Report.pdf and Project_Presentation.pptx from the CSV/PNG outputs.
python documentation/build_docs.py [--results results/smoke] [--label SMOKE]   (use --label FULL for real-data runs)"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/smoke"); ap.add_argument("--label", default="SMOKE")
ap.add_argument("--out", default="documentation"); a = ap.parse_args()
R, G, OUT = Path(a.results), Path(a.results) / "graphs", Path(a.out)
smoke = a.label.upper() == "SMOKE"
df = pd.read_csv(R / "metrics" / "summary.csv")
agg = df.groupby("config", sort=False)[["accuracy", "precision_macro", "recall_macro", "f1_macro", "avg_steps", "classifier_calls_per_image",
                                        "train_time_s", "inference_ms_per_image", "avg_episode_reward"]].mean()
n_img, split, seeds = int(df.n_images.iloc[0]), df.split.iloc[0], sorted(df.seed.unique())
bl = agg.loc["baseline"]
banner = ("SMOKE-TEST RESULTS ON A SYNTHETIC DATASET. Produced in a CPU-only sandbox without access to the Intel dataset; they verify that the "
          "pipeline runs end to end and must NOT be read as scientific evidence about the real task.") if smoke else "Results from the full experiment."

# ---------------------------------------------------------------- report
ss = getSampleStyleSheet(); B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=10); WARN = ParagraphStyle("w", parent=B, textColor=colors.HexColor("#8a1c1c"), backColor=colors.HexColor("#fdecec"), borderPadding=5)
doc = SimpleDocTemplate(str(OUT / "Project_Report.pdf"), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm,
                        title="Deep RL for Improving Image Classification Accuracy")
S = []
def sec(n, t, *paras):
    S.append(Paragraph(f"{n}. {t}", H1)); [S.append(Paragraph(p, B)) for p in paras]
def fig(name, w=13, cap=""):
    p = G / name
    if p.exists():
        from PIL import Image as PI; iw, ih = PI.open(p).size
        S.append(Image(str(p), w*cm, w*cm*ih/iw)); S.append(Paragraph(f"<i>{cap}</i>", B))
def table(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#223a5e")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)])); S.append(t); S.append(Spacer(1, 8))

S += [Spacer(1, 4*cm), Paragraph("Deep Reinforcement Learning for Improving Image Classification Accuracy", ParagraphStyle("t", parent=ss["Title"], fontSize=22, leading=28)),
      Paragraph("DQN, REINFORCE and Deep SARSA for informative-region selection on the Intel Image Classification dataset", ss["Heading3"]),
      Spacer(1, 1*cm), Paragraph("ECE Paris, MSc Artificial Intelligence, 2026<br/>Assignment proposed by Dr. Nisrine Zougagh", B), Spacer(1, 1*cm),
      Paragraph("<b>Results status:</b> " + banner, WARN), PageBreak()]
sec(2, "Abstract", "We implement a Gymnasium environment in which an agent moves and shrinks a square observation window over an image, a frozen ResNet-style CNN scores the crop, and the "
    "reward reflects the change in confidence for the true class. DQN, REINFORCE and Deep SARSA agents are trained under identical conditions and compared with the baseline CNN on whole images. "
    f"<b>{banner}</b> In that smoke test (synthetic data, {len(seeds)} seed, {n_img} {split} images) accuracy was "
    + ", ".join(f"{c} {agg.loc[c,'accuracy']:.3f}" for c in agg.index) + ". These numbers are too noisy and too artificial to rank the methods.")
sec(3, "Introduction", "CNN classifiers can be distracted by background content. The assignment proposes a lightweight RL agent that selects the most informative region before classification, and asks whether this beats classifying the full image.")
sec(4, "Problem statement", "Given an image x with label y and a trained classifier f, learn a policy that outputs a window w(x) such that f(crop(x, w)) is more often correct than f(x). The label may be used only to compute training rewards and offline metrics.")
sec(5, "Research objectives", "(1) Build the RL environment and three agents; (2) design a reward and training protocol; (3) compare baseline, DQN, REINFORCE and SARSA on accuracy, precision/recall/F1, reward, convergence, exploration steps and compute cost; (4) support sweeps over the hyper-parameters listed in the assignment.")
sec(6, "Background", "DQN (Mnih et al., 2015) approximates Q(s,a) with a neural network, using replay and a target network. REINFORCE (Williams, 1992) follows the Monte-Carlo policy gradient. SARSA (Rummery and Niranjan, 1994) is on-policy TD control; with image states we use a neural approximator (Deep SARSA). Region selection by RL relates to recurrent attention models (Mnih et al., 2014).")
sec(7, "Dataset", "Intel Image Classification (Kaggle, puneet6060): ~25k natural scenes, six classes (buildings, forest, glacier, mountain, sea, street) with seg_train, seg_test (labelled) and seg_pred (unlabelled). "
    + ("<b>The real dataset was not accessible in the build environment. The smoke test used a synthetic six-class dataset (coloured textured patches on noise) generated by data/make_synthetic.py.</b>" if smoke else ""))
fig("01_class_distribution.png", 11, "Figure 1. Class distribution per split."); fig("02_sample_images.png", 10, "Figure 2. Sample image per class.")
sec(8, "Data preprocessing", "The folder tree is inspected, not assumed. Train is split 85/15 (stratified, seeded); the labelled test set is untouched; leakage between splits is asserted in code. Images are resized to 224x224 and normalised with ImageNet statistics; class indices come from one fixed mapping; an LRU cache avoids loading all images into RAM.")
sec(9, "Baseline CNN", "ResNet18 with a six-way head (ImageNet weights when downloadable; random-init fallback). Adam, cosine schedule, early stopping, best checkpoint. "
    + ("In the smoke test the small fallback CNN was trained from scratch for up to 10 epochs." if smoke else ""))
fig("03_baseline_loss.png", 9, "Figure 3. Baseline loss."); fig("04_baseline_accuracy.png", 9, "Figure 4. Baseline accuracy.")
sec(10, "RL environment", "ImageRegionEnv follows Observation, Action, Reward, Next Observation. It loads images, keeps window coordinates, crops, resizes to 224x224, queries the classifier for prediction and confidence, computes the reward, applies the three termination rules and tracks the best window. At evaluation the environment never uses labels: improvement and best-window tracking use the maximum softmax confidence.")
sec(11, "State and action representation", "State: uint8 224x224x3 crop of the current window. Actions: up, down, left, right, shrink, select. The window is clamped to the image. Agent networks down-sample the state to 84x84 internally (CPU-feasibility decision) and receive no additional features.")
sec(12, "Reward function", "r<sub>t</sub> = (p<sub>t</sub> - p<sub>t-1</sub>) + 0.5 (c<sub>t</sub> - c<sub>t-1</sub>) - 0.01 - 0.005 &middot; 1[shrink] + 1[select] &middot; 0.5 (2c<sub>t</sub> - 1), where p<sub>t</sub> is the true-class probability on the current window and c<sub>t</sub> = 1 if the prediction is correct. "
    "The first term rewards confidence gains, the second correctness changes, the penalties discourage needless exploration, and the last term rewards stopping on a correct window. Labels are used only here.")
sec(13, "DQN", "Epsilon-greedy with linear decay, replay buffer, target network synchronised every N updates, Huber loss on y = r + &gamma; max<sub>a'</sub> Q<sub>target</sub>(s',a').")
sec(14, "REINFORCE", "Softmax policy; trajectories from several episodes; discounted returns G<sub>t</sub>; normalised returns as variance reduction; loss = -mean(log &pi;(a<sub>t</sub>|s<sub>t</sub>) G<sub>t</sub>) - &beta; H(&pi;).")
sec(15, "SARSA", "Deep SARSA: after each transition (s,a,r,s',a') update Q(s,a) towards r + &gamma; Q(s',a'), where a' is the action actually selected by the epsilon-greedy policy. No replay and no target network, which keeps the update on-policy.")
sec(16, "Experimental setup", f"Same splits, same frozen classifier, same environment parameters and same best-window prediction rule for all agents. Evaluated on the <b>{split}</b> split ({n_img} images), seeds {seeds}. "
    "Two controls are reported: an untrained random policy, and the accuracy of the initial window without any move (separates learning from centre-cropping). Sweep tooling: evaluation/ablation.py. "
    + ("<b>Smoke configuration: 200 training episodes per agent, tiny dataset, one seed. No hyper-parameter sweep was run.</b>" if smoke else ""))
sec(17, "Results", banner)
rows = [["config", "acc", "prec", "rec", "F1", "avg steps", "clf calls/img", "train s", "infer ms/img"]]
for c, r in agg.iterrows():
    rows.append([c, f"{r.accuracy:.3f}", f"{r.precision_macro:.3f}", f"{r.recall_macro:.3f}", f"{r.f1_macro:.3f}", f"{r.avg_steps:.2f}", f"{r.classifier_calls_per_image:.2f}", f"{r.train_time_s:.0f}", f"{r.inference_ms_per_image:.0f}"])
table(rows)
for f, c in [("05_dqn_reward.png", "DQN training reward."), ("06_reinforce_reward.png", "REINFORCE training reward."), ("07_sarsa_reward.png", "SARSA training reward."), ("08_rl_comparison.png", "RL algorithms compared."),
             ("09_accuracy_comparison.png", "Accuracy of the configurations."), ("10_prf_comparison.png", "Precision, recall, F1."), ("11_confusion_matrices.png", "Confusion matrices."),
             ("12_training_time.png", "Training time."), ("13_exploration_steps.png", "Exploration steps."), ("14_selected_windows.png", "Selected windows on original images.")]:
    fig(f, 14 if f.startswith(("11", "14")) else 9, "Figure: " + c)
sec(18, "Comparison and discussion")
dq, rf, sa, rn = (agg.loc[k] if k in agg.index else None for k in ("dqn", "reinforce", "sarsa", "random_policy"))
if smoke:
    S.append(Paragraph(f"Observed in the smoke test only: DQN reached {dq.accuracy:.3f} with {dq.avg_steps:.1f} steps/image against a baseline of {bl.accuracy:.3f}. REINFORCE ({rf.avg_steps:.1f} step/image) and SARSA ({sa.avg_steps:.1f}) were close to simply selecting the initial centred window (initial-window accuracy "
        f"{df[df.config=='dqn'].acc_initial_window_no_moves.iloc[0]:.3f}). The untrained random policy scored {rn.accuracy:.3f}, higher than REINFORCE and SARSA, which shows that part of any gain comes from cropping and from taking the best of several windows, not from a learned policy. "
        "REINFORCE's reward curve is flat because the policy collapsed to selecting immediately. With one seed and ~90 synthetic images (standard error roughly 3 points) none of these differences supports a claim that one algorithm is superior.", B))
else:
    S.append(Paragraph("Discuss the table and figures above; state differences as significant only if supported across seeds.", B))
sec(19, "Limitations", "Real Intel data and pretrained weights were unavailable during construction, so no real-data result exists in this delivery. The smoke run used one seed, 200 episodes, a small synthetic dataset and a weak baseline. Hyper-parameter sweeps were implemented but not executed. "
    "Evaluation picks the best window with the classifier's own confidence, which is a form of test-time search that also helps an untrained policy; the random-policy control quantifies this. The reward can make immediate selection attractive, which caused REINFORCE to collapse in the smoke run.")
sec(20, "Conclusion", "A complete, tested pipeline (dataset handling, baseline, environment with three termination rules, DQN, REINFORCE, Deep SARSA, evaluation, plots) is delivered. Whether RL region selection improves accuracy on the Intel dataset is <b>not yet experimentally established</b>; run main.py on the real data to find out.")
sec(21, "Future improvements", "Multiple seeds and sweeps on the real data; a larger or pretrained baseline; reward variants discouraging immediate selection; actor-critic agents; classifier fine-tuning on selected regions; multi-scale or non-square windows.")
sec(22, "References", "Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529-533.<br/>Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8, 229-256.<br/>"
    "Rummery, G. A., Niranjan, M. (1994). On-line Q-learning using connectionist systems. Cambridge University Engineering Department, Technical Report CUED/F-INFENG/TR 166.<br/>Sutton, R. S., Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed. MIT Press.<br/>"
    "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. CVPR.<br/>Mnih, V., Heess, N., Graves, A., Kavukcuoglu, K. (2014). Recurrent models of visual attention. NeurIPS.<br/>"
    "Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library. NeurIPS.<br/>Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.<br/>"
    "Intel Image Classification dataset, Kaggle: https://www.kaggle.com/datasets/puneet6060/intel-image-classification")
doc.build(S)

# ---------------------------------------------------------------- slides
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5); NAVY = RGBColor(0x22, 0x3A, 0x5E)
def slide(title, bullets=(), img=None, note=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(.5), Inches(.3), Inches(12.3), Inches(.9)).text_frame; tb.text = title
    tb.paragraphs[0].font.size, tb.paragraphs[0].font.bold, tb.paragraphs[0].font.color.rgb = Pt(30), True, NAVY
    w = 5.8 if img else 12.3
    if bullets:
        f = s.shapes.add_textbox(Inches(.6), Inches(1.4), Inches(w), Inches(5)).text_frame; f.word_wrap = True
        for i, b in enumerate(bullets):
            p = f.paragraphs[0] if i == 0 else f.add_paragraph(); p.text = "• " + b; p.font.size = Pt(18); p.space_after = Pt(8)
    if img and (G / img).exists():
        from PIL import Image as PI; iw, ih = PI.open(G / img).size; mw, mh = (6.6 if bullets else 11.5), 5.4; sc = min(mw / iw, mh / ih)
        s.shapes.add_picture(str(G / img), Inches(6.5 if bullets else .9), Inches(1.4), Inches(iw * sc), Inches(ih * sc))
    if smoke and note is not False:
        t = s.shapes.add_textbox(Inches(.5), Inches(6.9), Inches(12.3), Inches(.4)).text_frame; t.text = "SMOKE TEST on synthetic data - not a result on the Intel dataset"
        t.paragraphs[0].font.size, t.paragraphs[0].font.color.rgb = Pt(12), RGBColor(0xA0, 0x20, 0x20)
slide("Deep RL for Improving Image Classification", ["ECE Paris - MSc AI - 2026", "Assignment by Dr. Nisrine Zougagh", "Can an RL agent that selects an image region help a CNN classify better?"], note=False)
slide("Problem and motivation", ["Relevant content is surrounded by distractors", "Idea: an RL agent chooses the region the classifier sees", "Question: does it beat the CNN on the full image?"])
slide("Dataset", ["Intel Image Classification: ~25k scenes, 6 classes", "Train / stratified validation / official labelled test; seg_pred never scored", "Real data unavailable in build sandbox: synthetic stand-in for smoke tests"], "01_class_distribution.png")
slide("System architecture", ["Frozen CNN scores each crop", "Gymnasium env: window, crop, reward, termination", "Three agents, one shared training loop", "Evaluation + plots + CSVs"])
slide("CNN classifier", ["ResNet18, ImageNet weights if available, random-init fallback", "Adam, cosine LR, early stopping, best checkpoint"], "04_baseline_accuracy.png")
slide("RL environment", ["State: 224x224x3 crop", "Actions: up, down, left, right, shrink, select", "Terminate: max steps / no improvement / since best / select", "Evaluation is label-free"], "14_selected_windows.png")
slide("Reward", ["r = dP(true) + 0.5 dCorrect - step cost - shrink cost + select bonus", "Labels only in training reward and offline metrics"])
slide("DQN", ["Q-network, epsilon-greedy, replay, target network", "Target: r + gamma max Q_target(s',a')"], "05_dqn_reward.png")
slide("REINFORCE", ["Softmax policy, batches of episodes", "Normalised discounted returns, entropy bonus", "Smoke run: policy collapsed to immediate select"], "06_reinforce_reward.png")
slide("Deep SARSA", ["On-policy: target r + gamma Q(s',a') with the action actually taken", "No replay, no target network"], "07_sarsa_reward.png")
slide("Experimental methodology", ["Same splits, classifier, env and prediction rule for all", "Controls: random policy, initial window without moves", "Metrics: acc, P/R/F1, reward, steps, time", "Sweep tool for gamma, lr, epsilon, episodes, steps, window, reward"])
slide("Results: accuracy", [f"{c}: {r.accuracy:.3f}" for c, r in agg.iterrows()] + [f"{n_img} {split} images, {len(seeds)} seed(s)"], "09_accuracy_comparison.png")
slide("Results: precision / recall / F1", [], "10_prf_comparison.png")
slide("Results: cost", [f"{c}: {r.avg_steps:.1f} steps, {r.inference_ms_per_image:.0f} ms/img" for c, r in agg.iterrows()], "13_exploration_steps.png")
slide("Comparison", ["Gains over baseline cannot be attributed to learning yet", "Random policy beats REINFORCE/SARSA in the smoke run", "Need real data, several seeds, sweeps"], "08_rl_comparison.png")
slide("Limitations", ["No real-data experiment in this delivery", "One seed, 200 episodes, tiny synthetic set", "Best-window selection by confidence is itself test-time search"])
slide("Conclusion", ["Complete tested pipeline delivered", "RL benefit on Intel data: not yet established", "26 unit tests pass; sweeps implemented, not run"])
slide("Future work", ["Run full experiments, multi-seed", "Reward variants against immediate selection", "Actor-critic, fine-tune classifier on regions"])
prs.save(OUT / "Project_Presentation.pptx"); print("docs built")
