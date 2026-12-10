"""Hyper-parameter / design sweeps. Example:
   python -m evaluation.ablation --algo dqn --param agent.gamma --values 0.8 0.95 0.99 [--smoke]
Each value trains one agent (short run) and is scored on the validation split; results go to results/metrics/ablation_*.csv."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evaluation.evaluate import evaluate_agent
from training.common import prepare, train_agent
from utils import deep_update, load_config


def set_path(cfg, dotted, value):
    d = cfg; ks = dotted.split(".")
    for k in ks[:-1]: d = d[k]
    old = d[ks[-1]]; d[ks[-1]] = type(old)(value) if old is not None else value


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--algo", default="dqn"); ap.add_argument("--param", required=True)
    ap.add_argument("--values", nargs="+", required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--config")
    a = ap.parse_args(); base = load_config(a.config)
    if a.smoke: base = deep_update(base, yaml.safe_load(open("configs/smoke.yaml")))
    rows = []
    for v in a.values:
        cfg = deep_update(base, {}); set_path(cfg, a.param, v)
        cfg["paths"]["checkpoints"] = str(Path(base["paths"]["checkpoints"]) / "ablation")
        prep = prepare({**cfg, "paths": {**cfg["paths"], "checkpoints": base["paths"]["checkpoints"]}})
        info = train_agent(a.algo, cfg, cfg["seed"], prepared=prep)
        rows.append({"param": a.param, "value": v, "algo": a.algo, "best_val_acc": info["best_val_acc"],
                     "train_time_s": info["train_time_s"], "env_steps": info["env_steps"]})
    out = Path(base["paths"]["results"]) / "metrics" / f"ablation_{a.algo}_{a.param.replace('.', '_')}.csv"
    pd.DataFrame(rows).to_csv(out, index=False); print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
