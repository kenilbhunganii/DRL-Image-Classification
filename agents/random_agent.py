"""Untrained uniform-random policy: control experiment (same env, same best-window rule, no learning)."""
from __future__ import annotations
import random


class RandomAgent:
    name = "random"
    def __init__(self, n_actions: int = 6, seed: int = 0): self.n, self.rng = n_actions, random.Random(seed)
    def act(self, obs, explore: bool = True) -> int: return self.rng.randrange(self.n)
