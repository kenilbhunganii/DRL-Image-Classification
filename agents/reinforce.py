"""REINFORCE (Monte-Carlo policy gradient). Loss = -sum_t log pi(a_t|s_t) * (G_t - mean(G)) / std(G) - beta*H(pi).
G_t = sum_k gamma^k r_{t+k}. Return normalisation within the episode is the variance-reduction step (batched over several episodes)."""
from __future__ import annotations
from typing import Dict, List

import numpy as np
import torch
from torch.distributions import Categorical

from .base import CheckpointMixin, to_batch
from .networks import PolicyNet


def discounted_returns(rewards: List[float], gamma: float) -> np.ndarray:
    g, out = 0.0, np.zeros(len(rewards), dtype=np.float32)
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g; out[t] = g
    return out


class ReinforceAgent(CheckpointMixin):
    name = "reinforce"

    def __init__(self, cfg: Dict, device: torch.device, n_actions: int = 6):
        a = cfg["agent"]; self.device, self.n_actions, self.gamma = device, n_actions, a["gamma"]
        self.entropy_coef = a.get("entropy_coef", 0.01)
        self.pi = PolicyNet(n_actions, a["obs_size"], a["hidden"]).to(device)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=a["lr"]); self.updates = 0; self.epsilon = 0.0
        self._reset_traj()

    def _reset_traj(self): self.states: List[np.ndarray] = []; self.actions: List[int] = []; self.rewards: List[List[float]] = []

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        with torch.no_grad():
            logits = self.pi(to_batch(obs, self.device))
        if explore:
            return int(Categorical(logits=logits).sample().item())     # stochastic policy
        return int(logits.argmax(1).item())                           # greedy at test time

    def store_episode(self, states: List[np.ndarray], actions: List[int], rewards: List[float]) -> None:
        self.states.append(np.stack(states)); self.actions.append(np.array(actions)); self.rewards.append(rewards)

    def update(self) -> float | None:
        """Policy-gradient step on all stored episodes, then clear them."""
        if not self.states:
            return None
        S = torch.from_numpy(np.concatenate(self.states)).to(self.device)
        A = torch.from_numpy(np.concatenate(self.actions)).long().to(self.device)
        G = np.concatenate([discounted_returns(r, self.gamma) for r in self.rewards])
        G = torch.from_numpy(G).to(self.device)
        if len(G) > 1:
            G = (G - G.mean()) / (G.std() + 1e-8)
        dist = Categorical(logits=self.pi(S))
        loss = -(dist.log_prob(A) * G).mean() - self.entropy_coef * dist.entropy().mean()
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 10.0); self.opt.step(); self.updates += 1
        self._reset_traj(); return float(loss.item())

    def _state(self): return {"pi": self.pi.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates, "algo": self.name}
    def _load_state(self, ck): self.pi.load_state_dict(ck["pi"]); self.opt.load_state_dict(ck["opt"]); self.updates = ck["updates"]
