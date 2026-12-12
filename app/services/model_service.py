"""Integration layer between the Streamlit frontend and the existing backend.

Nothing here re-implements a model. Every prediction goes through the backend classes that produced the saved results:

* Baseline : classifiers.cnn.load_classifier / Classifier.predict_proba on the whole image resized to 224x224
             (identical to evaluation.evaluate.evaluate_baseline).
* DQN / REINFORCE / SARSA : agents.* loaded from the *_seed42_best.pt checkpoints and rolled out greedily in
             environment.image_env.ImageRegionEnv with training=False (identical to evaluation.evaluate.evaluate_agent).
             The prediction is the classifier output on the best window (max confidence, label-free).

Models are loaded lazily, once, and kept in a registry (the Streamlit layer caches the registry with st.cache_resource).
The code runs on CPU only, like the original experiments. No training code is imported or executed.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

import bootstrap  # noqa: F401  (puts the project root on sys.path)

ROOT = bootstrap.ROOT
CONFIG_PATH = ROOT / "configs" / "config.yaml"
CHECKPOINT_DIR = ROOT / "checkpoints"

MAX_SIDE = 1024      # frontend-only guard: very large photos are downscaled before inference
MIN_SIDE = 32


class ModelUnavailable(RuntimeError):
    """A checkpoint or backend module is missing / could not be loaded."""


class InvalidImage(ValueError):
    """The uploaded file is not a usable image."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    kind: str                 # "baseline" | "rl"
    checkpoint: str           # file name inside checkpoints/
    short: str
    description: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "baseline": ModelSpec("baseline", "Baseline ResNet18", "baseline", "baseline.pt", "ResNet18",
                          "Fine-tuned ResNet18 classifying the whole image (resized to 224x224)."),
    "dqn": ModelSpec("dqn", "DQN", "rl", "dqn_seed42_best.pt", "DQN",
                     "Value-based agent: moves/shrinks a window, the ResNet18 classifies the best window."),
    "reinforce": ModelSpec("reinforce", "REINFORCE", "rl", "reinforce_seed42_best.pt", "REINFORCE",
                           "Policy-gradient agent choosing window actions; ResNet18 classifies the best window."),
    "sarsa": ModelSpec("sarsa", "SARSA", "rl", "sarsa_seed42_best.pt", "SARSA",
                       "On-policy deep SARSA agent choosing window actions; ResNet18 classifies the best window."),
}
MODEL_ORDER = ["baseline", "dqn", "reinforce", "sarsa"]


def model_label(key: str) -> str:
    return MODEL_SPECS[key].label


def checkpoint_path(key: str) -> Path:
    return CHECKPOINT_DIR / MODEL_SPECS[key].checkpoint


def availability() -> Dict[str, Tuple[bool, str]]:
    """Cheap file-system check (no torch import). RL models also need the baseline classifier."""
    out: Dict[str, Tuple[bool, str]] = {}
    base_ok = checkpoint_path("baseline").exists()
    for k in MODEL_ORDER:
        p = checkpoint_path(k)
        if not p.exists():
            out[k] = (False, f"Checkpoint not found: checkpoints/{p.name}")
        elif k != "baseline" and not base_ok:
            out[k] = (False, "Needs checkpoints/baseline.pt (the frozen classifier used inside the RL environment)")
        else:
            out[k] = (True, f"checkpoints/{p.name}")
    return out


class _MemoryCache:
    """Drop-in for classifiers.dataset.ImageCache that serves the uploaded image instead of reading a path."""
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def get(self, path: str) -> np.ndarray:  # noqa: ARG002
        return self._arr


@dataclass
class PredictionResult:
    model_key: str
    model_label: str
    predicted_idx: int
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    inference_ms: float
    classifier_calls: int
    image_size: Tuple[int, int]                     # (width, height) after frontend preprocessing
    uses_region: bool
    steps: int = 0
    termination: str = ""
    actions: List[str] = field(default_factory=list)
    initial_window: Optional[Tuple[int, int, int]] = None      # (x, y, side)
    best_window: Optional[Tuple[int, int, int]] = None
    window_path: List[Tuple[int, int, int]] = field(default_factory=list)
    initial_window_class: Optional[str] = None
    crop: Optional[Image.Image] = None              # exactly what the classifier saw (224x224)

    def to_json(self) -> Dict[str, Any]:
        return {
            "model": self.model_label,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 6),
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
            "inference_ms": round(self.inference_ms, 2),
            "classifier_calls": self.classifier_calls,
            "image_size_wh": list(self.image_size),
            "region": None if not self.uses_region else {
                "best_window_xy_side": list(self.best_window) if self.best_window else None,
                "initial_window_xy_side": list(self.initial_window) if self.initial_window else None,
                "steps": self.steps,
                "termination": self.termination,
                "actions": self.actions,
                "initial_window_prediction": self.initial_window_class,
            },
        }


def prepare_image(file_or_image: Any) -> Image.Image:
    """Open an uploaded file (or PIL image) as RGB, honour EXIF rotation, downscale huge images."""
    try:
        im = file_or_image if isinstance(file_or_image, Image.Image) else Image.open(file_or_image)
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise InvalidImage("This file could not be read as an image. Use a JPG, PNG, BMP or WEBP file.") from exc
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        raise InvalidImage(f"Image is too small ({w}x{h}px). Use an image of at least {MIN_SIDE}px on each side.")
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return im


class ModelRegistry:
    """Loads backend models on first use and keeps them in memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cfg: Optional[Dict[str, Any]] = None
        self._device = None
        self._clf = None
        self._agents: Dict[str, Any] = {}

    # ---- loading -------------------------------------------------------------------------------------------
    def _runtime(self):
        if self._cfg is None:
            try:
                import torch
                from utils import load_config
            except Exception as exc:  # noqa: BLE001
                raise ModelUnavailable(f"Backend could not be imported ({type(exc).__name__}: {exc}). "
                                       "Activate the project's .venv and run `pip install -r requirements.txt`.") from exc
            self._cfg = load_config(str(CONFIG_PATH))
            self._device = torch.device("cpu")          # the project is CPU-only; never require CUDA
        return self._cfg, self._device

    def classifier(self):
        if self._clf is None:
            cfg, device = self._runtime()
            p = checkpoint_path("baseline")
            if not p.exists():
                raise ModelUnavailable(f"Baseline checkpoint not found: checkpoints/{p.name}")
            from classifiers.cnn import Classifier, load_classifier
            self._clf = Classifier(load_classifier(str(p), cfg["classifier"]["arch"], device), device)
        return self._clf

    def agent(self, key: str):
        if key not in self._agents:
            cfg, device = self._runtime()
            p = checkpoint_path(key)
            if not p.exists():
                raise ModelUnavailable(f"Checkpoint not found: checkpoints/{p.name}")
            if key == "dqn":
                from agents.dqn import DQNAgent as Agent
            elif key == "reinforce":
                from agents.reinforce import ReinforceAgent as Agent
            elif key == "sarsa":
                from agents.sarsa import SarsaAgent as Agent
            else:
                raise KeyError(key)
            ag = Agent(cfg, device)
            ag.load(str(p))
            if key == "reinforce":
                ag.pi.eval()
            else:
                ag.q.eval()
            if key == "dqn":
                ag.epsilon = 0.0
            self._agents[key] = ag
        return self._agents[key]

    def is_loaded(self, key: str) -> bool:
        return self._clf is not None if key == "baseline" else key in self._agents and self._clf is not None

    def warm_up(self, key: str) -> None:
        with self._lock:
            self.classifier()
            if key != "baseline":
                self.agent(key)

    # ---- inference -----------------------------------------------------------------------------------------
    def predict(self, image: Image.Image, key: str) -> PredictionResult:
        from classifiers.dataset import CLASSES, resize_uint8
        if key not in MODEL_SPECS:
            raise KeyError(f"Unknown model {key!r}")
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with self._lock:
            clf = self.classifier()
            ag = self.agent(key) if key != "baseline" else None
            cfg, _ = self._runtime()
            h, w = arr.shape[:2]

            if key == "baseline":
                t0 = time.perf_counter()
                model_in = resize_uint8(arr, 224)
                probs = clf.predict_proba(model_in[None])[0]
                ms = 1000 * (time.perf_counter() - t0)
                return self._result(key, probs, ms, calls=1, size=(w, h), crop=Image.fromarray(model_in), classes=CLASSES)

            from environment.image_env import ImageRegionEnv
            from environment.observation import ACTION_NAMES, Window, crop_resize
            t0 = time.perf_counter()
            env = ImageRegionEnv([("uploaded-image", 0)], clf, cfg["env"], training=False,
                                 cache=_MemoryCache(arr), seed=cfg["seed"], sequential=True)
            obs, info = env.reset(options={"index": 0})          # label is never used when training=False
            initial = info["window"]
            initial_pred = info["initial_pred"]
            path = [initial]; actions: List[str] = []
            done = False
            while not done:
                a = ag.act(obs, explore=False)
                actions.append(ACTION_NAMES[int(a)])
                obs, _r, term, trunc, info = env.step(a)
                path.append(info["window"]); done = term or trunc
            calls = int(env.stats["classifier_calls"])
            best = info["best_window"]
            crop = crop_resize(arr, Window(*best), 224)
            probs = clf.predict_proba(crop[None])[0]               # probability read-out for the chosen window
            ms = 1000 * (time.perf_counter() - t0)
            res = self._result(key, probs, ms, calls=calls, size=(w, h), crop=Image.fromarray(crop), classes=CLASSES)
            res.uses_region = True
            res.steps = int(info["steps"])
            res.termination = info.get("termination", "")
            res.actions = actions
            res.initial_window, res.best_window, res.window_path = tuple(initial), tuple(best), [tuple(p) for p in path]
            res.initial_window_class = CLASSES[int(initial_pred)]
            return res

    @staticmethod
    def _result(key, probs, ms, calls, size, crop, classes) -> PredictionResult:
        idx = int(np.argmax(probs))
        return PredictionResult(
            model_key=key, model_label=MODEL_SPECS[key].label, predicted_idx=idx, predicted_class=classes[idx],
            confidence=float(probs[idx]), probabilities={c: float(p) for c, p in zip(classes, probs)},
            inference_ms=float(ms), classifier_calls=int(calls), image_size=size, uses_region=False, crop=crop)


def get_registry() -> ModelRegistry:
    """Streamlit-cached singleton (falls back to a module-level singleton outside Streamlit, e.g. in tests)."""
    try:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _make() -> ModelRegistry:
            return ModelRegistry()
        return _make()
    except Exception:  # noqa: BLE001
        global _FALLBACK
        if _FALLBACK is None:
            _FALLBACK = ModelRegistry()
        return _FALLBACK


_FALLBACK: Optional[ModelRegistry] = None
