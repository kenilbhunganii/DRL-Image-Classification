"""Train baseline + DQN + REINFORCE + SARSA (all seeds).  python train_all.py [--smoke] [--resume] [--skip-baseline]"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import yaml

from training.common import prepare, train_agent
from training.train_classifier import train_baseline
from utils import deep_update, get_logger, load_config


def run(cfg, resume=False, skip_baseline=False) -> None:
    log = get_logger("drl", str(Path(cfg["paths"]["results"]) / "logs" / "training.log"))
    if not skip_baseline:
        log.info("baseline: %s", train_baseline(cfg))
    prep = prepare(cfg)
    for algo in ("dqn", "reinforce", "sarsa"):
        for seed in cfg["seeds"]:
            info = train_agent(algo, cfg, seed, resume, prepared=prep)
            (Path(cfg["paths"]["results"]) / "logs" / f"{algo}_seed{seed}_summary.json").write_text(
                json.dumps({k: v for k, v in info.items() if k != "val_curve"}, indent=2))
            log.info("%s seed %d done in %.1fs (best val acc %.3f)", algo, seed, info["train_time_s"], info["best_val_acc"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--skip-baseline", action="store_true")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.smoke: cfg = deep_update(cfg, yaml.safe_load(open("configs/smoke.yaml")))
    run(cfg, a.resume, a.skip_baseline)
