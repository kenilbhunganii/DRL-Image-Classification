"""Run the four-way comparison (baseline, DQN, REINFORCE, SARSA) and write CSV tables."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agents.dqn import DQNAgent
from classifiers.dataset import CLASSES
from evaluation.evaluate import evaluate_agent, evaluate_baseline
from evaluation.metrics import compute_metrics
from training.common import AGENTS, prepare


def load_agent(algo: str, cfg: Dict, seed: int, device):
    ag = AGENTS[algo](cfg, device)
    ag.load(str(Path(cfg["paths"]["checkpoints"]) / f"{algo}_seed{seed}_best.pt")); return ag


def run_comparison(cfg: Dict, split: str = "test", seeds: List[int] | None = None) -> pd.DataFrame:
    """split='test' uses the official labelled test set if present, otherwise falls back to validation (documented in output)."""
    splits, clf, device, cache = prepare(cfg)
    samples = getattr(splits, split) if getattr(splits, split) else splits.val
    used = split if getattr(splits, split) else "val"
    res = Path(cfg["paths"]["results"]); (res / "metrics").mkdir(parents=True, exist_ok=True); (res / "predictions").mkdir(exist_ok=True)
    seeds = seeds or cfg.get("seeds", [cfg["seed"]])
    train_info = {}
    for p in (res / "logs").glob("*_summary.json"):
        train_info[p.stem] = json.loads(p.read_text())
    rows, per_class = [], []
    def add(name, seed, out, train_time, extra=None):
        m = compute_metrics(out["y_true"], out["y_pred"])
        pd.DataFrame(m["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(res / "metrics" / f"confusion_{name}_seed{seed}.csv")
        pd.DataFrame({"y_true": out["y_true"], "y_pred": out["y_pred"], "steps": out["steps"]}).to_csv(res / "predictions" / f"{name}_seed{seed}.csv", index=False)
        rows.append({"config": name, "seed": seed, "split": used, "n_images": len(samples), "accuracy": m["accuracy"],
                     "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"], "f1_macro": m["f1_macro"],
                     "avg_steps": float(np.mean(out["steps"])), "avg_episode_reward": float(np.mean(out["rewards"])),
                     "inference_s_total": out["inference_s"], "inference_ms_per_image": out["per_image_ms"],
                     "classifier_calls_per_image": out["classifier_calls_per_image"], "train_time_s": train_time,
                     **(extra or {})})
        for c, v in m["per_class"].items(): per_class.append({"config": name, "seed": seed, "class": c, **v})
    base = evaluate_baseline(clf, samples, cache)
    add("baseline", seeds[0], base, train_info.get("baseline_summary", {}).get("train_time_s", float("nan")))
    for algo in ("dqn", "reinforce", "sarsa"):
        for s in seeds:
            ag = load_agent(algo, cfg, s, device)
            out = evaluate_agent(ag, clf, samples, cfg["env"], cache, s)
            tt = pd.read_csv(res / "logs" / f"{algo}_seed{s}_episodes.csv")["elapsed_s"].iloc[-1]
            mf = compute_metrics(out["y_true"], out["y_pred_final_window"])["accuracy"]
            mi = compute_metrics(out["y_true"], out["y_pred_initial_window"])["accuracy"]
            add(algo, s, out, float(tt), {"acc_final_window": mf, "acc_initial_window_no_moves": mi})
            pd.DataFrame({"x": [w[0] for w in out["best_windows"]], "y": [w[1] for w in out["best_windows"]],
                          "side": [w[2] for w in out["best_windows"]]}).to_csv(res / "predictions" / f"{algo}_seed{s}_windows.csv", index=False)
    # control: untrained random policy through the identical evaluation protocol
    from agents.random_agent import RandomAgent
    for s in seeds:
        out = evaluate_agent(RandomAgent(seed=s), clf, samples, cfg["env"], cache, s)
        add("random_policy", s, out, 0.0, {"acc_final_window": compute_metrics(out["y_true"], out["y_pred_final_window"])["accuracy"],
            "acc_initial_window_no_moves": compute_metrics(out["y_true"], out["y_pred_initial_window"])["accuracy"]})
    df = pd.DataFrame(rows); df.to_csv(res / "metrics" / "summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(res / "metrics" / "per_class.csv", index=False)
    return df
