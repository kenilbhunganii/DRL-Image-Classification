import json
from pathlib import Path

import numpy as np
import torch

from agents.reinforce import ReinforceAgent
from classifiers.cnn import Classifier, load_classifier
from classifiers.dataset import ImageCache, build_splits
from evaluation.evaluate import evaluate_agent
from evaluation.metrics import compute_metrics
from utils import load_config, set_seed


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    device = torch.device("cpu")

    print("Preparing official Intel test split...")
    splits = build_splits(
        cfg["data"]["root"],
        cfg["data"]["val_fraction"],
        cfg["seed"],
        cfg["data"].get("max_per_class")
    )

    if len(splits.test) != 3000:
        raise RuntimeError(
            f"Expected 3000 official test images, found {len(splits.test)}"
        )

    print("Loading frozen ResNet18...")
    model = load_classifier(
        str(Path("checkpoints") / "baseline.pt"),
        cfg["classifier"]["arch"],
        device
    )
    clf = Classifier(model, device)

    print("Loading trained REINFORCE checkpoint...")
    agent = ReinforceAgent(cfg, device)
    checkpoint_path = Path("checkpoints") / "reinforce_seed42_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint_info = agent.load(str(checkpoint_path))
    agent.pi.eval()

    print("Best checkpoint metadata:", {
        k: v for k, v in checkpoint_info.items()
        if k not in ("pi", "opt")
    })

    print("Evaluating all 3000 official test images...")
    results = evaluate_agent(
        agent,
        clf,
        splits.test,
        cfg["env"],
        ImageCache(1024),
        seed=cfg["seed"]
    )

    metrics = compute_metrics(results["y_true"], results["y_pred"])

    output = {
        "algorithm": "REINFORCE",
        "checkpoint": str(checkpoint_path),
        "test_images": len(splits.test),
        **metrics,
        "inference_seconds": results["inference_s"],
        "per_image_ms": results["per_image_ms"],
        "classifier_calls_per_image": results["classifier_calls_per_image"],
        "average_steps": float(np.mean(results["steps"])),
        "average_reward": float(np.mean(results["rewards"])),
        "per_class": metrics["per_class"],
    }

    output["confusion_matrix"] = np.asarray(
        output["confusion_matrix"]
    ).tolist()

    output_dir = Path("results") / "reinforce"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(output, f, indent=2)

    np.savez(
        output_dir / "test_predictions.npz",
        y_true=np.asarray(results["y_true"]),
        y_pred=np.asarray(results["y_pred"]),
        y_pred_final_window=np.asarray(results["y_pred_final_window"]),
        y_pred_initial_window=np.asarray(results["y_pred_initial_window"]),
        steps=np.asarray(results["steps"]),
        rewards=np.asarray(results["rewards"])
    )

    print("\n========== REINFORCE OFFICIAL TEST RESULTS ==========")
    print(json.dumps(output, indent=2))
    print("\nSaved to:", output_dir.resolve())


if __name__ == "__main__":
    main()
