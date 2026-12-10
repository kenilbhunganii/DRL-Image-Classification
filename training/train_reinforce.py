"""CLI: train the REINFORCE region-selection agent.  python -m training.train_reinforce [--smoke] [--seed N] [--resume]"""
from __future__ import annotations
import argparse, json
from training.common import train_agent
from utils import deep_update, load_config

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.smoke: cfg = deep_update(cfg, __import__("yaml").safe_load(open("configs/smoke.yaml")))
    res = train_agent("reinforce", cfg, a.seed if a.seed is not None else cfg["seed"], a.resume)
    print(json.dumps({k: v for k, v in res.items() if k != "val_curve"}, indent=2))

if __name__ == "__main__":
    main()
