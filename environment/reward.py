"""Reward function.

Training reward (uses ground truth, never exposed as observation):
    r_t = (p_t - p_{t-1})  +  lambda_c * (c_t - c_{t-1})  -  step_penalty  -  shrink_penalty * 1[a_t = shrink]
          + 1[a_t = select] * (lambda_f * (2 c_t - 1))
with p_t = classifier softmax probability of the TRUE class on the window, c_t = 1[argmax = true class].
The first term rewards confidence improvement, the second rewards correct decisions, the penalties
discourage unnecessary exploration, and the select bonus rewards stopping on a correct window
(and penalises stopping on an incorrect one).
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RewardConfig:
    step_penalty: float = 0.01
    shrink_penalty: float = 0.005
    lambda_correct: float = 0.5
    lambda_final: float = 0.5
    scale: float = 1.0


def compute_reward(p_prev: float, p_new: float, c_prev: bool, c_new: bool, is_shrink: bool, is_select: bool,
                   cfg: RewardConfig) -> float:
    r = (p_new - p_prev) + cfg.lambda_correct * (float(c_new) - float(c_prev))
    r -= cfg.step_penalty + (cfg.shrink_penalty if is_shrink else 0.0)
    if is_select:
        r += cfg.lambda_final * (2.0 * float(c_new) - 1.0)
    return float(cfg.scale * r)
