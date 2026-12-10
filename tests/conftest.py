import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import pytest, numpy as np

@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "data")); import make_synthetic
    d = tmp_path_factory.mktemp("syn"); make_synthetic.build(str(d), n_train=12, n_test=4, n_pred=3); return d

class DummyClf:
    """Deterministic fake classifier: probability of class 0 grows with mean red level of the crop."""
    def predict_proba(self, batch):
        m = batch.reshape(len(batch), -1).mean(1) / 255.0
        p = np.stack([m, (1 - m) / 5, (1 - m) / 5, (1 - m) / 5, (1 - m) / 5, (1 - m) / 5], 1)
        return p / p.sum(1, keepdims=True)

@pytest.fixture
def dummy_clf(): return DummyClf()

@pytest.fixture
def cfg():
    from utils import load_config
    return load_config()
