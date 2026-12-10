"""Create a SYNTHETIC stand-in dataset in the Kaggle Intel layout (for smoke tests only; NOT the real dataset).
Each class is a coloured/shaped patch placed at a random location on a noisy distractor background, so that
selecting the right region is genuinely useful."""
from __future__ import annotations
import argparse, os
import numpy as np
from PIL import Image

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
COLORS = [(200, 60, 60), (40, 160, 60), (220, 230, 255), (120, 100, 80), (30, 90, 200), (90, 90, 90)]


def make_image(c: int, rng: np.random.RandomState, size: int = 150) -> np.ndarray:
    img = rng.randint(60, 190, (size, size, 3)).astype(np.uint8)                    # distractor noise
    img = (img * 0.5 + np.array([rng.randint(0, 255) for _ in range(3)]) * 0.5).astype(np.uint8)
    s = rng.randint(40, 65); x, y = rng.randint(0, size - s), rng.randint(0, size - s)
    patch = np.zeros((s, s, 3), np.float32) + np.array(COLORS[c], np.float32)
    yy, xx = np.mgrid[0:s, 0:s]
    patch *= (0.75 + 0.25 * np.sin((xx if c % 2 == 0 else yy) / (2 + c)))[..., None]   # class-specific texture
    patch += rng.randn(s, s, 3) * 8
    img[y:y + s, x:x + s] = np.clip(patch, 0, 255).astype(np.uint8)
    return img


def build(out: str, n_train: int = 40, n_test: int = 15, n_pred: int = 6, seed: int = 0) -> None:
    rng = np.random.RandomState(seed)
    for split, n in (("seg_train", n_train), ("seg_test", n_test)):
        for c, name in enumerate(CLASSES):
            d = os.path.join(out, split, split, name); os.makedirs(d, exist_ok=True)
            for i in range(n):
                Image.fromarray(make_image(c, rng)).save(os.path.join(d, f"{i}.jpg"), quality=95)
    d = os.path.join(out, "seg_pred", "seg_pred"); os.makedirs(d, exist_ok=True)
    for i in range(n_pred):
        Image.fromarray(make_image(i % 6, rng)).save(os.path.join(d, f"{i}.jpg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n_train", type=int, default=40); ap.add_argument("--n_test", type=int, default=15)
    a = ap.parse_args(); build(a.out, a.n_train, a.n_test); print("synthetic dataset written to", a.out)
