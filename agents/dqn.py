"""Deep Q-Network: epsilon-greedy, experience replay, target network, Bellman targets y = r + gamma * max_a' Q_target(s',a')."""
from __future__ import annotations
import random
from collections import deque
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .base import CheckpointMixin, to_batch
from .networks import QNet


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf: deque = deque(maxlen=capacity)
    def push(self, s, a, r, s2, done): self.buf.append((s, a, r, s2, done))
    def sample(self, n: int):
        b = random.sample(self.buf, n); s, a, r, s2, d = zip(*b)
        return np.stack(s), np.array(a), np.array(r, dtype=np.float32), np.stack(s2), np.array(d, dtype=np.float32)
    def __len__(self): return len(self.buf)


class DQNAgent(CheckpointMixin):
    name = "dqn"

    def __init__(self, cfg: Dict, device: torch.device, n_actions: int = 6):
        a = cfg["agent"]; self.device, self.n_actions = device, n_actions
        self.gamma, self.batch_size, self.target_update = a["gamma"], a["batch_size"], a["target_update"]
        self.q = QNet(n_actions, a["obs_size"], a["hidden"]).to(device)
        self.target = QNet(n_actions, a["obs_size"], a["hidden"]).to(device)
        self.target.load_state_dict(self.q.state_dict()); self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=a["lr"])
        self.buffer = ReplayBuffer(a["buffer_size"]); self.updates = 0; self.epsilon = 1.0

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(self.q(to_batch(obs, self.device)).argmax(1).item())

    def observe(self, s, a, r, s2, done) -> None:
        self.buffer.push(s, a, r, s2, done)

    def update(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s, s2 = torch.from_numpy(s).to(self.device), torch.from_numpy(s2).to(self.device)
        a, r, d = (torch.from_numpy(x).to(self.device) for x in (a, r, d))
        q = self.q(s).gather(1, a.long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            y = r + self.gamma * (1.0 - d) * self.target(s2).max(1).values       # Bellman target
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.opt.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def _state(self): return {"q": self.q.state_dict(), "target": self.target.state_dict(), "opt": self.opt.state_dict(),
                              "updates": self.updates, "epsilon": self.epsilon, "algo": self.name}
    def _load_state(self, ck):
        self.q.load_state_dict(ck["q"]); self.target.load_state_dict(ck["target"]); self.opt.load_state_dict(ck["opt"])
        self.updates, self.epsilon = ck["updates"], ck["epsilon"]
