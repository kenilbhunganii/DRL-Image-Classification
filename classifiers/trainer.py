"""Training / evaluation loop for the baseline classifier."""
from __future__ import annotations
import csv, logging, time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .cnn import save_checkpoint

log = logging.getLogger("drl")


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval(); ys, ps, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item(); n += len(y)
        ps.append(out.argmax(1).cpu().numpy()); ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(n, 1)


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, cfg: Dict, device: torch.device,
        history_csv: str) -> List[Dict]:
    """Adam + cosine LR, AMP on CUDA, early stopping on validation loss, best checkpoint saved."""
    c = cfg["classifier"]
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(c["epochs"], 1))
    use_amp = bool(c.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    crit = nn.CrossEntropyLoss()
    best, bad, hist = float("inf"), 0, []
    for ep in range(1, c["epochs"] + 1):
        model.train(); t0 = time.perf_counter(); tl, tc, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); n += len(y)
        sched.step()
        yv, pv, vl = predict_loader(model, val_loader, device)
        row = {"epoch": ep, "train_loss": tl / n, "train_acc": tc / n, "val_loss": vl,
               "val_acc": float((yv == pv).mean()), "epoch_time_s": time.perf_counter() - t0}
        hist.append(row)
        log.info("epoch %d | train loss %.4f acc %.4f | val loss %.4f acc %.4f", ep, row["train_loss"], row["train_acc"], vl, row["val_acc"])
        if vl < best:
            best, bad = vl, 0
            save_checkpoint(model, c["checkpoint"], {"arch": c["arch"], "epoch": ep, "val_loss": vl})
        else:
            bad += 1
            if bad >= c["patience"]:
                log.info("early stopping at epoch %d", ep); break
    Path(history_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(history_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)
    return hist
