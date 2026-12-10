import numpy as np, torch
from classifiers.dataset import build_splits
from classifiers.cnn import build_model, save_checkpoint, load_classifier
from evaluation.metrics import compute_metrics
from evaluation.evaluate import evaluate_agent, evaluate_baseline
from agents.dqn import DQNAgent

def test_metrics_perfect_and_known():
    m = compute_metrics([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]); assert m["accuracy"] == 1 and m["f1_macro"] == 1
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1]); assert m["accuracy"] == 0.75 and m["confusion_matrix"][0, 1] == 1 and m["confusion_matrix"].shape == (6, 6)

def test_classifier_checkpoint_roundtrip(tmp_path):
    m = build_model("small", False); p = str(tmp_path / "c.pt"); save_checkpoint(m, p, {"arch": "small"})
    m2 = load_classifier(p, "small"); x = torch.randn(2, 3, 64, 64)
    assert torch.allclose(m.eval()(x), m2(x), atol=1e-5)

def test_pretrained_fallback_does_not_crash():
    assert build_model("resnet18", True) is not None

def test_evaluation_runs(synth, dummy_clf, cfg):
    sp = build_splits(synth, 0.25, 1); s = sp.test[:6]
    b = evaluate_baseline(dummy_clf, s); assert len(b["y_pred"]) == 6
    ag = DQNAgent(cfg, torch.device("cpu")); ag.epsilon = 0.0; out = evaluate_agent(ag, dummy_clf, s, cfg["env"])
    assert len(out["y_pred"]) == 6 and all(1 <= st <= cfg["env"]["max_steps"] for st in out["steps"]) and len(out["best_windows"]) == 6
