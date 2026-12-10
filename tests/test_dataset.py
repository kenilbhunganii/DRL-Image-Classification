import numpy as np, pytest
from classifiers.dataset import (CLASSES, CLASS_TO_IDX, build_splits, assert_no_leakage, discover_layout, ImageClsDataset, resize_uint8, class_distribution)

def test_layout_discovery(synth):
    l = discover_layout(synth); assert l.train_dir and l.test_dir and l.pred_dir

def test_split_stratified_no_leak(synth):
    sp = build_splits(synth, 0.25, 1); assert_no_leakage(sp)
    assert len(sp.test) == 24 and len(sp.unlabeled) == 3
    d = class_distribution(sp.val); assert max(d.values()) - min(d.values()) <= 1

def test_mapping_consistent(): assert [CLASS_TO_IDX[c] for c in CLASSES] == list(range(6))

def test_preprocessing_shape_and_norm(synth):
    sp = build_splits(synth, 0.25, 1); x, y = ImageClsDataset(sp.train)[0]
    assert tuple(x.shape) == (3, 224, 224) and x.dtype.is_floating_point and abs(float(x.mean())) < 3

def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError): discover_layout(tmp_path / "nope")
