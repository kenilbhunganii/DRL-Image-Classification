"""Shared training loop for DQN / REINFORCE / SARSA on the same environment and protocol."""
from __future__ import annotations
import csv, os, time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from agents.base import linear_epsilon
from agents.dqn import DQNAgent
from agents.reinforce import ReinforceAgent
from agents.sarsa import SarsaAgent
from classifiers.cnn import Classifier, load_classifier
from classifiers.dataset import ImageCache, Splits, assert_no_leakage, build_splits
from environment.image_env import ImageRegionEnv
from evaluation.evaluate import evaluate_agent
from utils import get_device, get_logger, set_seed

AGENTS = {"dqn": DQNAgent, "reinforce": ReinforceAgent, "sarsa": SarsaAgent}
LOG_FIELDS = ["episode", "reward", "steps", "best_p_true", "best_correct", "epsilon", "loss", "elapsed_s", "classifier_calls"]


def prepare(cfg: Dict):
    """Build splits + frozen classifier. Returns (splits, classifier, device, cache)."""
    device = get_device(cfg["device"])
    splits = build_splits(cfg["data"]["root"], cfg["data"]["val_fraction"], cfg["seed"], cfg["data"].get("max_per_class"))
    assert_no_leakage(splits)
    ck = Path(cfg["paths"]["checkpoints"]) / "baseline.pt"
    if not ck.exists():
        raise FileNotFoundError(f"Baseline checkpoint {ck} not found. Run training/train_classifier.py first.")
    clf = Classifier(load_classifier(str(ck), cfg["classifier"]["arch"], device), device)
    return splits, clf, device, ImageCache(1024)


def train_agent(algo: str, cfg: Dict, seed: int, resume: bool = False, prepared=None) -> Dict:
    """Train one agent; returns summary dict (training time, final log path, checkpoint paths)."""
    splits, clf, device, cache = prepared or prepare(cfg)
    set_seed(seed)
    a, ck_dir = cfg["agent"], Path(cfg["paths"]["checkpoints"])
    res_dir = Path(cfg["paths"]["results"]); (res_dir / "logs").mkdir(parents=True, exist_ok=True)
    log = get_logger("drl", str(res_dir / "logs" / "training.log"))
    tag = f"{algo}_seed{seed}"
    env = ImageRegionEnv(splits.train, clf, cfg["env"], training=True, cache=cache, seed=seed)
    agent = AGENTS[algo](cfg, device)
    log_csv, last_ck, best_ck = res_dir / "logs" / f"{tag}_episodes.csv", ck_dir / f"{tag}_last.pt", ck_dir / f"{tag}_best.pt"
    start_ep, rows, best_val, elapsed0 = 0, [], -1.0, 0.0
    if resume and last_ck.exists():
        ck = agent.load(str(last_ck)); start_ep, best_val, elapsed0 = ck["episode"], ck.get("best_val", -1.0), ck.get("elapsed", 0.0)
        if log_csv.exists():
            rows = [dict(r) for r in csv.DictReader(open(log_csv))]
        log.info("Resumed %s from episode %d", tag, start_ep)
    val_samples = splits.val[: a["val_images"]]; val_curve = []
    t0 = time.perf_counter(); batch_n = a.get("reinforce_batch", 4)
    states, actions, rewards = [], [], []
    for ep in range(start_ep, a["episodes"]):
        if algo != "reinforce":
            agent.epsilon = linear_epsilon(ep, a["eps_start"], a["eps_end"], a["eps_decay_episodes"])
        obs, info = env.reset(); done, losses = False, []
        states, actions, rewards = [], [], []
        act = agent.act(obs, True)                                     # SARSA needs a' chosen before the update
        while not done:
            s = obs
            obs, r, term, trunc, info = env.step(act); done = term or trunc
            if algo == "dqn":
                agent.observe(s, act, r, obs, float(term or trunc)); l = agent.update()
                act = agent.act(obs, True) if not done else act
            elif algo == "sarsa":
                nxt = agent.act(obs, True) if not done else act
                l = agent.update(s, act, r, obs, nxt, term or trunc); act = nxt
            else:
                states.append(s); actions.append(act); rewards.append(r); l = None
                act = agent.act(obs, True) if not done else act
            if l is not None: losses.append(l)
        if algo == "reinforce":
            agent.store_episode(states, actions, rewards)
            if (ep + 1) % batch_n == 0:
                l = agent.update(); losses.append(l) if l is not None else None
        row = {"episode": ep + 1, "reward": env.ep_reward, "steps": info["steps"], "best_p_true": info["best_p_true"],
               "best_correct": int(info["best_pred"] == info["label"]), "epsilon": agent.epsilon,
               "loss": float(np.mean(losses)) if losses else float("nan"), "elapsed_s": elapsed0 + time.perf_counter() - t0,
               "classifier_calls": env.stats["classifier_calls"]}
        rows.append(row)
        if (ep + 1) % a["eval_every"] == 0 or ep + 1 == a["episodes"]:
            ev = evaluate_agent(agent, clf, val_samples, cfg["env"], cache, seed)
            vacc = float(np.mean(np.array(ev["y_true"]) == np.array(ev["y_pred"]))); val_curve.append((ep + 1, vacc))
            log.info("%s ep %d | reward(last10) %.3f | val acc %.3f | avg steps %.1f", tag, ep + 1,
                     np.mean([r_["reward"] for r_ in rows[-10:]]), vacc, np.mean(ev["steps"]))
            if vacc > best_val:
                best_val = vacc; agent.save(str(best_ck), {"episode": ep + 1, "val_acc": vacc})
            agent.save(str(last_ck), {"episode": ep + 1, "best_val": best_val, "elapsed": elapsed0 + time.perf_counter() - t0})
            with open(log_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS); w.writeheader(); w.writerows(rows)
    train_time = elapsed0 + time.perf_counter() - t0
    if not best_ck.exists():
        agent.save(str(best_ck), {"episode": a["episodes"]})
    with open(log_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS); w.writeheader(); w.writerows(rows)
    return {"algo": algo, "seed": seed, "train_time_s": train_time, "episodes": len(rows), "best_val_acc": best_val,
            "val_curve": val_curve, "log_csv": str(log_csv), "best_ckpt": str(best_ck), "classifier_calls": env.stats["classifier_calls"],
            "env_steps": env.stats["steps"]}
