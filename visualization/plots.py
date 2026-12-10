"""All result plots (PNG) from the CSV logs/metrics."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classifiers.dataset import CLASSES, class_distribution

COL = {"baseline": "#555555", "dqn": "#1f77b4", "reinforce": "#d62728", "sarsa": "#2ca02c"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_class_distribution(splits, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.25
    for i, (nm, s) in enumerate([("train", splits.train), ("val", splits.val), ("test", splits.test)]):
        if s:
            d = class_distribution(s); ax.bar(np.arange(6) + i * w, [d[c] for c in CLASSES], w, label=nm)
    ax.set_xticks(np.arange(6) + w); ax.set_xticklabels(CLASSES); ax.set_ylabel("images"); ax.set_title("Class distribution per split"); ax.legend()
    _save(fig, out / "01_class_distribution.png")


def plot_samples(splits, cache, out: Path) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(9, 6))
    for c, ax in enumerate(axs.ravel()):
        p = next(p for p, y in splits.train if y == c); ax.imshow(cache.get(p)); ax.set_title(CLASSES[c]); ax.axis("off")
    fig.suptitle("Sample image per class"); _save(fig, out / "02_sample_images.png")


def plot_baseline_curves(hist_csv: str, out: Path) -> None:
    h = pd.read_csv(hist_csv)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(h.epoch, h.train_loss, label="train"); ax.plot(h.epoch, h.val_loss, label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss"); ax.set_title("Baseline CNN loss"); ax.legend(); _save(fig, out / "03_baseline_loss.png")
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(h.epoch, h.train_acc, label="train"); ax.plot(h.epoch, h.val_acc, label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.set_title("Baseline CNN accuracy"); ax.legend(); _save(fig, out / "04_baseline_accuracy.png")


def _smooth(x, k=10): x = np.asarray(x, float); k = min(k, len(x)); return np.convolve(x, np.ones(k) / k, mode="valid")


def plot_reward_curves(logs: Dict[str, str], out: Path) -> None:
    for i, algo in enumerate(("dqn", "reinforce", "sarsa"), start=5):
        if algo not in logs: continue
        d = pd.read_csv(logs[algo]); fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(d.episode, d.reward, alpha=.3, color=COL[algo], label="episode reward")
        ax.plot(d.episode[len(d) - len(_smooth(d.reward)):], _smooth(d.reward), color=COL[algo], label="moving avg (10)")
        ax.set_xlabel("episode"); ax.set_ylabel("reward"); ax.set_title(f"{algo.upper()} training reward"); ax.legend(); _save(fig, out / f"0{i}_{algo}_reward.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, p in logs.items():
        d = pd.read_csv(p); s = _smooth(d.reward); ax.plot(d.episode[len(d) - len(s):], s, color=COL[algo], label=algo.upper())
    ax.set_xlabel("episode"); ax.set_ylabel("moving-average reward"); ax.set_title("RL algorithm comparison (training reward)"); ax.legend()
    _save(fig, out / "08_rl_comparison.png")


def _bar(df: pd.DataFrame, cols: List[str], title: str, ylabel: str, path: Path, labels=None) -> None:
    g = df.groupby("config", sort=False)[cols].agg(["mean", "std"]).fillna(0); fig, ax = plt.subplots(figsize=(7, 4)); w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(np.arange(len(g)) + i * w, g[c]["mean"], w, yerr=g[c]["std"], label=(labels or cols)[i], capsize=3)
    ax.set_xticks(np.arange(len(g)) + w * (len(cols) - 1) / 2); ax.set_xticklabels(g.index); ax.set_ylabel(ylabel); ax.set_title(title)
    if len(cols) > 1: ax.legend()
    _save(fig, path)


def plot_comparisons(df: pd.DataFrame, out: Path) -> None:
    sp = df.split.iloc[0]
    _bar(df, ["accuracy"], f"Accuracy of the four configurations ({sp} split)", "accuracy", out / "09_accuracy_comparison.png")
    _bar(df, ["precision_macro", "recall_macro", "f1_macro"], "Macro precision / recall / F1", "score", out / "10_prf_comparison.png", ["precision", "recall", "F1"])
    _bar(df[df.config != "baseline"], ["train_time_s"], "RL agent training time", "seconds", out / "12_training_time.png")
    _bar(df, ["avg_steps"], "Average exploration steps per image", "steps", out / "13_exploration_steps.png")


def plot_confusions(res: Path, out: Path, seed_for: Dict[str, int]) -> None:
    names = list(seed_for); fig, axs = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(np.atleast_1d(axs), names):
        cm = pd.read_csv(res / "metrics" / f"confusion_{n}_seed{seed_for[n]}.csv", index_col=0).values
        ax.imshow(cm, cmap="Blues"); ax.set_title(n); ax.set_xticks(range(6)); ax.set_yticks(range(6))
        ax.set_xticklabels(CLASSES, rotation=60, fontsize=7); ax.set_yticklabels(CLASSES, fontsize=7)
        for i in range(6):
            for j in range(6): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.suptitle("Confusion matrices (rows = true, cols = predicted)"); _save(fig, out / "11_confusion_matrices.png")
