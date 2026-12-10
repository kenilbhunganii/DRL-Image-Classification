"""Neural networks shared by the three agents (CNN encoder on the 224x224x3 state, down-sampled inside the net)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from classifiers.dataset import IMAGENET_MEAN, IMAGENET_STD


class ConvEncoder(nn.Module):
    """Takes uint8-valued (N,224,224,3) tensors, scales to [0,1], bilinearly resizes to `obs_size`, applies 3 conv layers.
    The *state* stays 224x224x3; the resize is part of the network (documented design decision for CPU feasibility)."""
    def __init__(self, obs_size: int = 84, hidden: int = 256, width: int = 32):
        super().__init__()
        self.obs_size = obs_size
        self.conv = nn.Sequential(
            nn.Conv2d(3, width, 8, 4), nn.ReLU(), nn.Conv2d(width, width * 2, 4, 2), nn.ReLU(),
            nn.Conv2d(width * 2, width * 2, 3, 1), nn.ReLU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 3, obs_size, obs_size)).numel()
        self.fc = nn.Sequential(nn.Linear(n, hidden), nn.ReLU())
        self.out_dim = hidden
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # x: (N,H,W,3) uint8 or float 0..255
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.obs_size, self.obs_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.fc(self.conv(x).flatten(1))


class QNet(nn.Module):
    """Action-value network Q(s, .) used by DQN and Deep SARSA."""
    def __init__(self, n_actions: int = 6, obs_size: int = 84, hidden: int = 256):
        super().__init__()
        self.enc = ConvEncoder(obs_size, hidden); self.head = nn.Linear(hidden, n_actions)
    def forward(self, x): return self.head(self.enc(x))


class PolicyNet(nn.Module):
    """Policy network pi(a|s) (logits) used by REINFORCE."""
    def __init__(self, n_actions: int = 6, obs_size: int = 84, hidden: int = 256):
        super().__init__()
        self.enc = ConvEncoder(obs_size, hidden); self.head = nn.Linear(hidden, n_actions)
    def forward(self, x): return self.head(self.enc(x))
