
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from classifiers.cnn import load_classifier, Classifier
from classifiers.dataset import build_splits, ImageCache
from evaluation.evaluate import evaluate_baseline
from evaluation.metrics import compute_metrics

CONFIG_ROOT = "data/intel"
CHECKPOINT = "checkpoints/baseline.pt"
OUTPUT = Path("results/baseline")

OUTPUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")

print("Loading test dataset...")
splits = build_splits(CONFIG_ROOT, val_fraction=0.15, seed=42)
print(f"Test images: {len(splits.test)}")

print("Loading trained baseline model...")
model = load_classifier(CHECKPOINT, device=device)
classifier = Classifier(model, device)

print("Evaluating on official test dataset...")
result = evaluate_baseline(
    classifier,
    splits.test,
    cache=ImageCache(512),
    chunk=8
)

metrics = compute_metrics(result["y_true"], result["y_pred"])

report = classification_report(
    result["y_true"],
    result["y_pred"],
    target_names=["buildings", "forest", "glacier",
                  "mountain", "sea", "street"],
    zero_division=0
)

summary = {
    "test_images": len(splits.test),
    "accuracy": metrics["accuracy"],
    "precision_macro": metrics["precision_macro"],
    "recall_macro": metrics["recall_macro"],
    "f1_macro": metrics["f1_macro"],
    "inference_seconds": result["inference_s"],
    "per_image_ms": result["per_image_ms"],
    "per_class": metrics["per_class"],
    "confusion_matrix": metrics["confusion_matrix"].tolist()
}

(OUTPUT / "baseline_test_metrics.json").write_text(
    json.dumps(summary, indent=2)
)

(OUTPUT / "baseline_classification_report.txt").write_text(report)

print("\nBASELINE TEST RESULTS")
print(json.dumps(summary, indent=2))
print("\nClassification report:")
print(report)
print(f"\nResults saved in: {OUTPUT}")
