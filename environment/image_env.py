"""Gymnasium environment: an agent moves/shrinks a square window over an image; a frozen CNN scores the crop.

Observation: uint8 RGB crop resized to 224x224x3 (no extra info, as required by the assignment).
Actions: 0 up, 1 down, 2 left, 3 right, 4 shrink, 5 select.
Termination: select action | max steps | max consecutive steps w/o improvement | max steps since best.
Label policy: with `training=True` the metric driving reward/improvement/best tracking is the true-class
probability. With `training=False` labels are NEVER used inside the env: improvement and best-window tracking use
the classifier's max softmax confidence; labels are only attached to `info` for offline metrics.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from classifiers.dataset import ImageCache, Sample
from .observation import (ACTION_NAMES, SELECT, SHRINK, Window, apply_action, crop_resize, initial_window)
from .reward import RewardConfig, compute_reward


class ImageRegionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, samples: Sequence[Sample], classifier, env_cfg: Dict[str, Any], training: bool = True,
                 cache: Optional[ImageCache] = None, obs_size: int = 224, seed: int = 0, sequential: bool = False):
        super().__init__()
        self.samples, self.clf, self.cfg, self.training = list(samples), classifier, env_cfg, training
        self.cache, self.obs_size, self.sequential = cache or ImageCache(), obs_size, sequential
        self.rng = np.random.RandomState(seed); self._ptr = 0
        self.observation_space = spaces.Box(0, 255, (obs_size, obs_size, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(6)
        self.rcfg = RewardConfig(env_cfg.get("step_penalty", 0.01), env_cfg.get("shrink_penalty", 0.005),
                                 env_cfg.get("lambda_correct", 0.5), env_cfg.get("lambda_final", 0.5))
        self.stats: Dict[str, float] = {"episodes": 0, "steps": 0, "classifier_calls": 0}
        self.img: Optional[np.ndarray] = None

    # ---- helpers ----
    def _score(self, w: Window) -> Tuple[float, float, int, np.ndarray]:
        """Return (metric, true_prob_or_nan, pred, probs) for the window. metric is label-free when not training."""
        crop = crop_resize(self.img, w, self.obs_size)
        probs = self.clf.predict_proba(crop[None])[0]
        self.stats["classifier_calls"] += 1
        pred = int(probs.argmax())
        # Ground-truth confidence is a training-only signal. During validation/testing,
        # the policy and environment must remain label-blind.
        if self.training:
            p_true = float(probs[self.label])
            metric = p_true
        else:
            p_true = float("nan")
            metric = float(probs.max())
        return metric, p_true, pred, probs

    def _obs(self) -> np.ndarray:
        return crop_resize(self.img, self.win, self.obs_size)

    # ---- gym API ----
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        if options and "index" in options:
            idx = int(options["index"])
        elif self.sequential:
            idx = self._ptr % len(self.samples); self._ptr += 1
        else:
            idx = int(self.rng.randint(len(self.samples)))
        self.sample_idx = idx
        path, self.label = self.samples[idx]
        self.img = self.cache.get(path)
        H, W = self.img.shape[:2]
        self.win = initial_window(H, W, self.cfg["start_frac"])
        self.min_side = max(8, int(round(min(H, W) * self.cfg["min_frac"])))
        self.t = 0; self.no_improve = 0; self.since_best = 0
        self.metric, self.p_true, self.pred, _ = self._score(self.win)
        self.initial_pred, self.initial_window_ = self.pred, self.win.copy()
        self.best_metric, self.best_win, self.best_pred, self.best_p_true = self.metric, self.win.copy(), self.pred, self.p_true
        self.ep_reward = 0.0; self.stats["episodes"] += 1
        return self._obs(), self._info()

    def _info(self) -> Dict[str, Any]:
        return {"window": self.win.as_tuple(), "best_window": self.best_win.as_tuple(), "pred": self.pred,
                "best_pred": self.best_pred, "initial_pred": self.initial_pred, "metric": self.metric,
                "best_metric": self.best_metric, "label": self.label if self.training else None,
                "steps": self.t, "p_true": self.p_true, "best_p_true": self.best_p_true}

    def step(self, action: int):
        H, W = self.img.shape[:2]; self.t += 1; self.stats["steps"] += 1
        terminated = truncated = False
        prev_ptrue, prev_metric = self.p_true, self.metric
        prev_correct = (self.pred == self.label) if self.training else False
        if action != SELECT:
            self.win = apply_action(self.win, int(action), H, W, self.cfg["move_frac"], self.cfg["shrink_factor"], self.min_side)
        else:
            terminated = True
        self.metric, self.p_true, self.pred, _ = self._score(self.win)
        # improvement bookkeeping (label-free in evaluation mode)
        if self.metric > prev_metric + 1e-6: self.no_improve = 0
        else: self.no_improve += 1
        if self.metric > self.best_metric + 1e-6:
            self.best_metric, self.best_win, self.best_pred, self.best_p_true = self.metric, self.win.copy(), self.pred, self.p_true
            self.since_best = 0
        else:
            self.since_best += 1
        reason = "select" if terminated else ""
        if not terminated:
            if self.t >= self.cfg["max_steps"]: truncated, reason = True, "max_steps"
            elif self.no_improve >= self.cfg["max_no_improve"]: truncated, reason = True, "no_improve"
            elif self.since_best >= self.cfg["max_since_best"]: truncated, reason = True, "since_best"
        # reward always computed from the true label (training signal); never fed to the agent.
        if self.training:
            reward = compute_reward(prev_ptrue, self.p_true, prev_correct, self.pred == self.label,
                                    action == SHRINK, action == SELECT, self.rcfg)
        else:
            # Evaluation must not calculate a reward from ground-truth labels.
            reward = 0.0
        self.ep_reward += reward
        info = self._info(); info["termination"] = reason
        return self._obs(), reward, terminated, truncated, info
