"""Evaluation of the baseline (whole image) and RL region-selection pipelines on a labelled split.
Labels are used ONLY after the fact to score predictions; inside the environment (training=False) decisions are label-free."""
from __future__ import annotations
import time
from typing import Dict, List, Sequence

import numpy as np

from classifiers.dataset import ImageCache, Sample, resize_uint8
from environment.image_env import ImageRegionEnv


def evaluate_baseline(clf, samples: Sequence[Sample], cache: ImageCache | None = None, chunk: int = 32) -> Dict:
    cache = cache or ImageCache(); preds: List[int] = []; t0 = time.perf_counter()
    for i in range(0, len(samples), chunk):
        batch = np.stack([resize_uint8(cache.get(p), 224) for p, _ in samples[i:i + chunk]])
        preds += clf.predict_proba(batch).argmax(1).tolist()
    dt = time.perf_counter() - t0
    return {"y_true": [y for _, y in samples], "y_pred": preds, "inference_s": dt, "per_image_ms": 1000 * dt / max(len(samples), 1),
            "steps": [0] * len(samples), "rewards": [0.0] * len(samples), "classifier_calls_per_image": 1.0}


def evaluate_agent(agent, clf, samples: Sequence[Sample], env_cfg: Dict, cache: ImageCache | None = None, seed: int = 0) -> Dict:
    """Run the greedy policy once per image. Prediction = classifier output on the best window (max confidence, label-free)."""
    env = ImageRegionEnv(samples, clf, env_cfg, training=False, cache=cache, seed=seed, sequential=True)
    y_true, y_best, y_final, steps, rews, wins, init = [], [], [], [], [], [], []
    t0 = time.perf_counter(); calls0 = env.stats["classifier_calls"]
    for i in range(len(samples)):
        obs, info = env.reset(options={"index": i}); done = False
        while not done:
            a = agent.act(obs, explore=False)
            obs, r, term, trunc, info = env.step(a); done = term or trunc
        # Labels are read only here, after the label-blind policy rollout, for offline scoring.
        y_true.append(samples[i][1]); y_best.append(info["best_pred"]); y_final.append(info["pred"]); init.append(info["initial_pred"])
        steps.append(info["steps"]); rews.append(env.ep_reward); wins.append(info["best_window"])
    dt = time.perf_counter() - t0
    return {"y_true": y_true, "y_pred": y_best, "y_pred_final_window": y_final, "y_pred_initial_window": init,
            "steps": steps, "rewards": rews, "best_windows": wins, "inference_s": dt, "per_image_ms": 1000 * dt / max(len(samples), 1),
            "classifier_calls_per_image": (env.stats["classifier_calls"] - calls0) / max(len(samples), 1)}
