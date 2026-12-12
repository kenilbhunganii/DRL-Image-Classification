"""Tests for the Streamlit frontend integration layer (run with: python -m pytest tests/test_frontend.py -q).

They use the real saved results and real checkpoints. No training runs and nothing in results/ or checkpoints/ is written.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
for p in (str(ROOT), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from PIL import Image  # noqa: E402

pytest.importorskip("streamlit")
from services import analytics_service as A  # noqa: E402
from services import metrics_service as M  # noqa: E402
from services import model_service as S  # noqa: E402

needs_ckpt = pytest.mark.skipif(not all(ok for ok, _ in S.availability().values()), reason="checkpoints missing")


def _scene(w=320, h=240):
    rng = np.random.RandomState(0)
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2] = (130, 175, 230)
    a[h // 2:] = (25, 90, 170)
    return Image.fromarray((a + rng.randint(0, 18, a.shape)).astype(np.uint8))


def test_metrics_match_saved_json():
    raw = M.load_raw()
    df = M.summary_frame(raw)
    assert list(df.key) == [k for k in M.MODEL_ORDER if k in raw]
    for _, r in df.iterrows():
        assert r["Accuracy"] == pytest.approx(100 * raw[r["key"]]["accuracy"])
        assert r["Macro F1"] == pytest.approx(100 * raw[r["key"]]["f1_macro"])
    assert M.problems() == []


def test_confusion_matrices_are_6x6_and_sum_to_test_size():
    for k, cm in M.confusion_matrices().items():
        a = np.asarray(cm)
        assert a.shape == (6, 6)
        assert a.sum() == M.load_raw()[k]["test_images"]


def test_rl_logs_load_and_handle_missing_columns():
    for k in A.RL_KEYS:
        df = A.load_episodes(k)
        assert df is not None and len(df) == 300
        assert set(A.EPISODE_COLUMNS) <= set(df.columns)
    assert not A.available_columns(A.load_episodes("reinforce"))["epsilon"]      # REINFORCE has no epsilon
    assert A.available_columns(A.load_episodes("dqn"))["epsilon"]
    assert not A.load_validation().empty


def test_invalid_images_raise_readable_errors():
    with pytest.raises(S.InvalidImage):
        S.prepare_image(io.BytesIO(b"definitely not an image"))
    with pytest.raises(S.InvalidImage):
        S.prepare_image(Image.new("RGB", (10, 10)))
    big = S.prepare_image(Image.new("RGB", (3000, 2000)))
    assert max(big.size) == S.MAX_SIDE


@needs_ckpt
@pytest.mark.parametrize("key", S.MODEL_ORDER)
def test_prediction_goes_through_real_backend(key):
    reg = S.ModelRegistry()
    res = reg.predict(S.prepare_image(_scene()), key)
    assert res.predicted_class in M.CLASSES
    assert sum(res.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert 0 <= res.confidence <= 1 and res.inference_ms > 0
    assert res.uses_region == (key != "baseline")
    if res.uses_region:
        x, y, s = res.best_window
        assert 0 <= x and 0 <= y and x + s <= res.image_size[0] and y + s <= res.image_size[1]
    json.dumps(res.to_json())


@needs_ckpt
def test_frontend_matches_backend_evaluate_functions(tmp_path):
    import torch
    from agents.sarsa import SarsaAgent
    from classifiers.cnn import Classifier, load_classifier
    from classifiers.dataset import CLASSES, ImageCache
    from evaluation.evaluate import evaluate_agent, evaluate_baseline
    from utils import load_config

    cfg, dev = load_config(), torch.device("cpu")
    clf = Classifier(load_classifier(str(ROOT / "checkpoints" / "baseline.pt"), cfg["classifier"]["arch"], dev), dev)
    path = tmp_path / "img.png"
    _scene().save(path)
    img = S.prepare_image(Image.open(path))
    reg = S.ModelRegistry()
    ref = evaluate_baseline(clf, [(str(path), 0)], ImageCache(2), chunk=1)
    assert reg.predict(img, "baseline").predicted_class == CLASSES[ref["y_pred"][0]]
    ag = SarsaAgent(cfg, dev)
    ag.load(str(ROOT / "checkpoints" / "sarsa_seed42_best.pt"))
    ag.q.eval()
    ref = evaluate_agent(ag, clf, [(str(path), 0)], cfg["env"], ImageCache(2), seed=cfg["seed"])
    res = reg.predict(img, "sarsa")
    assert res.predicted_class == CLASSES[ref["y_pred"][0]] and res.best_window == tuple(ref["best_windows"][0])


@pytest.mark.parametrize("page", ["views/overview.py", "views/try_model.py", "views/comparison.py", "views/class_performance.py",
                                  "views/rl_analytics.py", "views/about.py"])
def test_every_page_renders(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
