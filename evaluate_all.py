"""Evaluate all four configurations, write CSVs and all plots.  python evaluate_all.py [--smoke] [--split test|val]"""
from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import yaml

from evaluation.comparison import load_agent, run_comparison
from training.common import prepare
from utils import deep_update, load_config
from visualization import plots
from visualization.image_visualization import plot_selected_windows


def run(cfg, split="test") -> pd.DataFrame:
    df = run_comparison(cfg, split)
    res = Path(cfg["paths"]["results"]); g = res / "graphs"
    splits, clf, device, cache = prepare(cfg); seed = cfg["seeds"][0]
    plots.plot_class_distribution(splits, g); plots.plot_samples(splits, cache, g)
    plots.plot_baseline_curves(str(res / "logs" / "baseline_history.csv"), g)
    plots.plot_reward_curves({a: str(res / "logs" / f"{a}_seed{seed}_episodes.csv") for a in ("dqn", "reinforce", "sarsa")}, g)
    plots.plot_comparisons(df, g)
    plots.plot_confusions(res, g, {n: (cfg["seeds"][0]) for n in ("baseline", "dqn", "reinforce", "sarsa")})
    samples = getattr(splits, split) or splits.val
    plot_selected_windows({a: load_agent(a, cfg, seed, device) for a in ("dqn", "reinforce", "sarsa")}, clf, samples, cfg["env"], cache, g / "14_selected_windows.png")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--split", default="test")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.smoke: cfg = deep_update(cfg, yaml.safe_load(open("configs/smoke.yaml")))
    print(run(cfg, a.split).groupby("config", sort=False)[["accuracy", "f1_macro", "avg_steps", "train_time_s"]].mean().round(4))
