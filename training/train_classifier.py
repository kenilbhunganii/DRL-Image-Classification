"""CLI: train the baseline CNN on whole images.  python -m training.train_classifier [--smoke]"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from classifiers.cnn import build_model, load_classifier
from classifiers.dataset import ImageCache, ImageClsDataset, assert_no_leakage, build_splits
from classifiers.trainer import fit
from utils import deep_update, get_device, get_logger, load_config, set_seed


def train_baseline(cfg) -> dict:
    set_seed(cfg["seed"]); device = get_device(cfg["device"])
    res = Path(cfg["paths"]["results"]); (res / "logs").mkdir(parents=True, exist_ok=True)
    log = get_logger("drl", str(res / "logs" / "training.log"))
    sp = build_splits(cfg["data"]["root"], cfg["data"]["val_fraction"], cfg["seed"], cfg["data"].get("max_per_class"))
    assert_no_leakage(sp); log.info("layout: %s | train %d val %d test %d", sp.layout.notes, len(sp.train), len(sp.val), len(sp.test))
    cache = ImageCache(2048); nw = cfg["data"]["num_workers"]; bs = cfg["classifier"]["batch_size"]
    tl = DataLoader(ImageClsDataset(sp.train, cfg["data"]["img_size"], True, cache), bs, shuffle=True, num_workers=nw)
    vl = DataLoader(ImageClsDataset(sp.val, cfg["data"]["img_size"], False, cache), bs, num_workers=nw)
    model = build_model(cfg["classifier"]["arch"], cfg["classifier"]["pretrained"])
    cfg["classifier"]["checkpoint"] = str(Path(cfg["paths"]["checkpoints"]) / "baseline.pt")
    import time; t0 = time.perf_counter()
    hist = fit(model, tl, vl, cfg, device, str(res / "logs" / "baseline_history.csv"))
    out = {"train_time_s": time.perf_counter() - t0, "epochs_run": len(hist), "best_val_loss": min(h["val_loss"] for h in hist)}
    (res / "logs" / "baseline_summary.json").write_text(json.dumps(out, indent=2)); return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.smoke: cfg = deep_update(cfg, yaml.safe_load(open("configs/smoke.yaml")))
    print(json.dumps(train_baseline(cfg), indent=2))


if __name__ == "__main__":
    main()
