"""Deep SARSA (on-policy TD control with a CNN action-value approximator).

Update after each transition (s,a,r,s',a'):  y = r + gamma * Q(s',a')   (a' is the action ACTUALLY taken by the
epsilon-greedy behaviour policy, not the max), loss = Huber(Q(s,a), y).  No replay buffer and no target network:
that is what keeps it on-policy and distinguishes it from DQN. Tabular SARSA is not applicable to raw image states.
"""
from __future__ import annotations
import random
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .base import CheckpointMixin, to_batch
from .networks import QNet


class SarsaAgent(CheckpointMixin):
    name = "sarsa"

    def __init__(self, cfg: Dict, device: torch.device, n_actions: int = 6):
        a = cfg["agent"]; self.device, self.n_actions, self.gamma = device, n_actions, a["gamma"]
        self.q = QNet(n_actions, a["obs_size"], a["hidden"]).to(device)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=a["lr"]); self.epsilon = 1.0; self.updates = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(self.q(to_batch(obs, self.device)).argmax(1).item())

    def update(self, s, a: int, r: float, s2, a2: int, done: bool) -> float:
        q_sa = self.q(to_batch(s, self.device))[0, a]
        with torch.no_grad():
            q_next = 0.0 if done else self.q(to_batch(s2, self.device))[0, a2].item()   # on-policy bootstrap
        y = torch.tensor(r + self.gamma * q_next, device=self.device, dtype=q_sa.dtype)
        loss = F.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.opt.step(); self.updates += 1
        return float(loss.item())

    def _state(self): return {"q": self.q.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates,
                              "epsilon": self.epsilon, "algo": self.name}
    def _load_state(self, ck):
        self.q.load_state_dict(ck["q"]); self.opt.load_state_dict(ck["opt"]); self.updates, self.epsilon = ck["updates"], ck["epsilon"]
