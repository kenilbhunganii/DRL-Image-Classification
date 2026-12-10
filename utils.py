"""Shared helpers: config loading, seeding, device selection, logging."""
from __future__ import annotations
import copy, logging, os, random, time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load YAML config; `overrides` is a nested dict merged on top."""
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        logging.getLogger("drl").warning("CUDA requested but unavailable; using CPU")
        return torch.device("cpu")
    return torch.device(pref)


def get_logger(name: str = "drl", log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
    if log_file and not any(isinstance(h, logging.FileHandler) and h.baseFilename == str(Path(log_file).resolve())
                            for h in logger.handlers):
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = logging.FileHandler(log_file); fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s")); logger.addHandler(fh)
    return logger


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0
