"""Loads the *saved* experiment results (results/**/test_metrics.json). Nothing is recomputed or altered here."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import pandas as pd

import bootstrap

ROOT = bootstrap.ROOT
RESULTS = ROOT / "results"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_LABELS = [c.title() for c in CLASSES]

METRIC_FILES = {
    "baseline": RESULTS / "baseline" / "baseline_test_metrics.json",
    "dqn": RESULTS / "dqn" / "test_metrics.json",
    "reinforce": RESULTS / "reinforce" / "test_metrics.json",
    "sarsa": RESULTS / "sarsa" / "test_metrics.json",
}
MODEL_ORDER = ["baseline", "dqn", "reinforce", "sarsa"]
MODEL_LABELS = {"baseline": "Baseline ResNet18", "dqn": "DQN", "reinforce": "REINFORCE", "sarsa": "SARSA"}


def load_raw() -> Dict[str, Dict[str, Any]]:
    """Return {model_key: parsed JSON}. Missing or unreadable files are skipped (and reported by `problems`)."""
    out: Dict[str, Dict[str, Any]] = {}
    for k, p in METRIC_FILES.items():
        if p.exists():
            try:
                out[k] = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
    return out


def problems() -> List[str]:
    msgs = []
    for k, p in METRIC_FILES.items():
        if not p.exists():
            msgs.append(f"Missing results file: {p.relative_to(ROOT).as_posix()}")
        else:
            try:
                json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                msgs.append(f"Unreadable results file: {p.relative_to(ROOT).as_posix()}")
    return msgs


def summary_frame(raw: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
    """One row per model. Percent columns are 0-100. Baseline calls/steps follow evaluation.evaluate.evaluate_baseline
    (one whole-image classifier call, zero agent steps); every other value is read from the JSON files."""
    raw = load_raw() if raw is None else raw
    rows = []
    for k in MODEL_ORDER:
        d = raw.get(k)
        if not d:
            continue
        rows.append({
            "key": k,
            "Model": MODEL_LABELS[k],
            "Accuracy": 100 * d["accuracy"],
            "Precision": 100 * d["precision_macro"],
            "Recall": 100 * d["recall_macro"],
            "Macro F1": 100 * d["f1_macro"],
            "ms / image": d.get("per_image_ms"),
            "Total inference (min)": (d["inference_seconds"] / 60.0) if d.get("inference_seconds") is not None else None,
            "Classifier calls / image": d.get("classifier_calls_per_image", 1.0 if k == "baseline" else None),
            "Avg. steps": d.get("average_steps", 0.0 if k == "baseline" else None),
            "Test images": d.get("test_images"),
        })
    return pd.DataFrame(rows)


def best_models(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Best model(s) per metric (ties are all returned: REINFORCE and SARSA have identical saved metrics)."""
    out: Dict[str, List[str]] = {}
    for col, higher in [("Accuracy", True), ("Precision", True), ("Recall", True), ("Macro F1", True), ("ms / image", False)]:
        if col not in df or df[col].dropna().empty:
            continue
        target = df[col].max() if higher else df[col].min()
        out[col] = df.loc[(df[col] - target).abs() < 1e-9, "Model"].tolist()
    return out


def per_class_frame(raw: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
    raw = load_raw() if raw is None else raw
    rows = []
    for k in MODEL_ORDER:
        d = raw.get(k)
        if not d or "per_class" not in d:
            continue
        for c in CLASSES:
            m = d["per_class"].get(c)
            if m:
                rows.append({"key": k, "Model": MODEL_LABELS[k], "Class": c.title(), "Precision": 100 * m["precision"],
                             "Recall": 100 * m["recall"], "F1": 100 * m["f1"], "Support": m.get("support")})
    return pd.DataFrame(rows)


def confusion_matrices(raw: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, List[List[int]]]:
    raw = load_raw() if raw is None else raw
    return {k: d["confusion_matrix"] for k, d in raw.items() if "confusion_matrix" in d}


def dataset_info(raw: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Split sizes come from the real training log line 'train N val N test N'; test class counts from the JSON supports."""
    raw = load_raw() if raw is None else raw
    info: Dict[str, Any] = {"train": None, "val": None, "test": None, "total": None, "class_support": {}}
    log = RESULTS / "logs" / "training.log"
    if log.exists():
        m = None
        for m in re.finditer(r"train (\d+) val (\d+) test (\d+)", log.read_text(encoding="utf-8", errors="ignore")):
            pass
        if m:
            tr, va, te = (int(x) for x in m.groups())
            info.update(train=tr, val=va, test=te, total=tr + va + te)
    for d in raw.values():
        if "per_class" in d:
            info["class_support"] = {c.title(): v["support"] for c, v in d["per_class"].items() if "support" in v}
            if info["test"] is None:
                info["test"] = d.get("test_images")
            break
    if info["test"] is None:
        for d in raw.values():
            if d.get("test_images"):
                info["test"] = d["test_images"]; break
    return info


def clean_checkpoint_name(raw_path: Optional[str]) -> Optional[str]:
    return raw_path.replace("\\", "/").split("/")[-1] if raw_path else None
