"""Baseline / reward-giving CNN classifier (ResNet18 transfer learning with a no-download fallback)."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from .dataset import CLASSES, to_tensor

log = logging.getLogger("drl")


class SmallCNN(nn.Module):
    """Light fallback architecture (used when arch='small')."""
    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 128), nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x): return self.fc(self.features(x).flatten(1))


def build_model(arch: str = "resnet18", pretrained: bool = True, num_classes: int = len(CLASSES)) -> nn.Module:
    if arch == "small":
        return SmallCNN(num_classes)
    if arch != "resnet18":
        raise ValueError(f"Unsupported arch {arch}")
    model = None
    if pretrained:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            log.info("Loaded ImageNet-pretrained ResNet18")
        except Exception as e:  # offline / blocked download -> documented fallback
            log.warning("Pretrained weights unavailable (%s). Falling back to random initialisation.", type(e).__name__)
    if model is None:
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_checkpoint(model: nn.Module, path: str, extra: Optional[dict] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES, **(extra or {})}, path)


def load_classifier(path: str, arch: str = "resnet18", device: torch.device = torch.device("cpu")) -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck.get("arch", arch), pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    return model


class Classifier:
    """Frozen inference wrapper used by the RL environment. Input: uint8 (N,224,224,3) arrays."""
    def __init__(self, model: nn.Module, device: torch.device):
        self.model, self.device = model.to(device).eval(), device
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def predict_proba(self, batch_uint8: np.ndarray) -> np.ndarray:
        x = to_tensor(batch_uint8).to(self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()
