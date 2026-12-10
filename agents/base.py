"""Common agent utilities: epsilon schedule and checkpointing."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def linear_epsilon(ep: int, start: float, end: float, decay_eps: int) -> float:
    return float(max(end, start - (start - end) * ep / max(decay_eps, 1)))


def to_batch(obs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(obs)).to(device).unsqueeze(0)


class CheckpointMixin:
    """Subclasses define `_state()` and `_load_state()`."""
    def save(self, path: str, extra: Dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({**self._state(), **(extra or {})}, path)

    def load(self, path: str) -> Dict[str, Any]:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self._load_state(ck); return ck
