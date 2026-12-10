"""Dataset discovery, splitting, and cached image loading for the Intel Image Classification dataset."""
from __future__ import annotations
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}   # single source of truth for label mapping
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

Sample = Tuple[str, int]


@dataclass
class DatasetLayout:
    train_dir: Optional[Path] = None
    test_dir: Optional[Path] = None       # labelled test dir (class sub-folders)
    pred_dir: Optional[Path] = None       # unlabelled prediction images
    notes: List[str] = field(default_factory=list)


def _class_subdirs(d: Path) -> Dict[str, Path]:
    return {p.name.lower(): p for p in d.iterdir() if p.is_dir() and p.name.lower() in CLASS_TO_IDX}


def discover_layout(root: str | Path) -> DatasetLayout:
    """Inspect the folder tree instead of assuming it (handles Kaggle's nested seg_train/seg_train)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}. See README for download instructions.")
    layout = DatasetLayout()
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if len(_class_subdirs(d)) == len(CLASSES):
            low = str(d.relative_to(root)).lower()
            if "train" in low and layout.train_dir is None:
                layout.train_dir = d
            elif "test" in low and layout.test_dir is None:
                layout.test_dir = d
            elif layout.train_dir is None:
                layout.train_dir = d
        elif "pred" in d.name.lower() and layout.pred_dir is None and any(Path(f).suffix.lower() in IMG_EXT for f in filenames):
            layout.pred_dir = d
    if layout.train_dir is None:
        raise FileNotFoundError(f"No folder with the six class sub-folders found under {root}")
    layout.notes.append(f"train={layout.train_dir}")
    layout.notes.append(f"test={layout.test_dir} (labelled)" if layout.test_dir else "test=None")
    layout.notes.append(f"pred={layout.pred_dir} (unlabelled, never scored)" if layout.pred_dir else "pred=None")
    return layout


def list_samples(class_root: Path) -> List[Sample]:
    out: List[Sample] = []
    for name, d in sorted(_class_subdirs(class_root).items()):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                out.append((str(f), CLASS_TO_IDX[name]))
    return out


@dataclass
class Splits:
    train: List[Sample]
    val: List[Sample]
    test: List[Sample]            # empty when no labelled test set exists
    unlabeled: List[str]
    layout: DatasetLayout


def subsample(samples: List[Sample], per_class: Optional[int], seed: int) -> List[Sample]:
    if not per_class:
        return samples
    rng = np.random.RandomState(seed)
    out: List[Sample] = []
    for c in range(len(CLASSES)):
        items = [s for s in samples if s[1] == c]
        idx = rng.permutation(len(items))[:per_class]
        out += [items[i] for i in sorted(idx)]
    return out


def build_splits(root: str | Path, val_fraction: float = 0.15, seed: int = 42,
                 max_per_class: Optional[int] = None) -> Splits:
    """Stratified train/val split of the official train folder; official labelled test set kept untouched."""
    layout = discover_layout(root)
    full = list_samples(layout.train_dir)
    full = subsample(full, max_per_class, seed)
    labels = [s[1] for s in full]
    tr, va = train_test_split(full, test_size=val_fraction, stratify=labels, random_state=seed)
    test = list_samples(layout.test_dir) if layout.test_dir else []
    test = subsample(test, max_per_class, seed)
    unl = [str(p) for p in sorted(layout.pred_dir.iterdir()) if p.suffix.lower() in IMG_EXT] if layout.pred_dir else []
    return Splits(tr, va, test, unl, layout)


def assert_no_leakage(splits: Splits) -> None:
    # Check every pair of splits; subset comparisons miss partial overlaps.
    names = ("train", "val", "test")
    sets = {k: {p for p, _ in getattr(splits, k)} for k in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sets[a] & sets[b]
            if overlap:
                example = next(iter(overlap))
                raise AssertionError(f"Data leakage between {a} and {b}; example: {example}")


class ImageCache:
    """Small LRU cache of decoded RGB uint8 arrays (hybrid RAM/disk strategy from the assignment, sec. 5.2)."""
    def __init__(self, capacity: int = 512):
        self.capacity = capacity; self._d: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def get(self, path: str) -> np.ndarray:
        if path in self._d:
            self._d.move_to_end(path); return self._d[path]
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        self._d[path] = arr
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)
        return arr


def resize_uint8(arr: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) uint8 -> normalised (N,3,H,W) float tensor."""
    x = batch_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class ImageClsDataset(Dataset):
    """Whole-image dataset used by the baseline CNN (resize to 224, normalise, optional flip augmentation)."""
    def __init__(self, samples: List[Sample], img_size: int = 224, augment: bool = False, cache: Optional[ImageCache] = None):
        self.samples, self.img_size, self.augment = samples, img_size, augment
        self.cache = cache or ImageCache()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, y = self.samples[i]
        arr = resize_uint8(self.cache.get(path), self.img_size)
        if self.augment and np.random.rand() < 0.5:
            arr = arr[:, ::-1].copy()
        return to_tensor(arr[None])[0], y


def class_distribution(samples: List[Sample]) -> Dict[str, int]:
    cnt = {c: 0 for c in CLASSES}
    for _, y in samples:
        cnt[CLASSES[y]] += 1
    return cnt
