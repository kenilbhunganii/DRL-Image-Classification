"""Entry point.  python main.py --smoke   (synthetic smoke pipeline)   |   python main.py   (full pipeline on real data)"""
from __future__ import annotations
import argparse, subprocess, sys
import yaml

import evaluate_all, train_all
from utils import deep_update, load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--split", default="test")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.smoke:
        cfg = deep_update(cfg, yaml.safe_load(open("configs/smoke.yaml")))
        subprocess.check_call([sys.executable, "data/make_synthetic.py", "--out", cfg["data"]["root"]])
    train_all.run(cfg, a.resume); print(evaluate_all.run(cfg, a.split)[["config", "seed", "accuracy", "f1_macro"]])
