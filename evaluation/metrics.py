"""Classification metrics."""
from __future__ import annotations
from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from classifiers.dataset import CLASSES


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASSES)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pc, rc, fc, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision_macro": float(p), "recall_macro": float(r),
            "f1_macro": float(f), "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
            "per_class": {c: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sup[i])}
                          for i, c in enumerate(CLASSES)}}
