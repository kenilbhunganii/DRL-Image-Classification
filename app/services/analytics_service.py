"""Reads the saved RL training logs (results/logs/*_episodes.csv, training.log, baseline_history.csv)."""
from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

import bootstrap

ROOT = bootstrap.ROOT
LOGS = ROOT / "results" / "logs"
RL_KEYS = ["dqn", "reinforce", "sarsa"]
EPISODE_COLUMNS = ["episode", "reward", "steps", "best_p_true", "best_correct", "epsilon", "loss", "elapsed_s", "classifier_calls"]
SEED = 42


def load_episodes(key: str) -> Optional[pd.DataFrame]:
    """Episode CSV with every expected column present (missing ones become NaN so charts can skip them)."""
    p = LOGS / f"{key}_seed{SEED}_episodes.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return None
    for c in EPISODE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def available_columns(df: Optional[pd.DataFrame]) -> Dict[str, bool]:
    """Which columns carry real data (REINFORCE has epsilon == 0 everywhere, it is not epsilon-greedy)."""
    if df is None:
        return {}
    return {
        "reward": df["reward"].notna().any(),
        "steps": df["steps"].notna().any(),
        "epsilon": df["epsilon"].notna().any() and float(df["epsilon"].fillna(0).abs().max()) > 0,
        "loss": df["loss"].notna().any(),
        "classifier_calls": df["classifier_calls"].notna().any(),
        "elapsed_s": df["elapsed_s"].notna().any(),
        "best_correct": df["best_correct"].notna().any(),
    }


_VAL_RE = re.compile(r"\|\s*(\w+?)_seed(\d+) ep (\d+) \| reward\(last10\) (-?[\d.]+) \| val acc ([\d.]+) \| avg steps ([\d.]+)")


def load_validation() -> pd.DataFrame:
    """Periodic validation accuracy written by training/common.py into results/logs/training.log."""
    p = LOGS / "training.log"
    cols = ["algo", "seed", "episode", "reward_last10", "val_acc", "avg_steps"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    rows = []
    for m in _VAL_RE.finditer(p.read_text(encoding="utf-8", errors="ignore")):
        a, s, ep, rw, va, st = m.groups()
        rows.append((a, int(s), int(ep), float(rw), 100 * float(va), float(st)))
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    return df[df.seed == SEED].drop_duplicates(["algo", "episode"], keep="last").sort_values(["algo", "episode"])


def baseline_history() -> Optional[pd.DataFrame]:
    p = LOGS / "baseline_history.csv"
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return None


def _total_calls(df: pd.DataFrame) -> float:
    """The CSV column is cumulative (it equals sum(steps) + episodes), so the total is its last value."""
    s = df["classifier_calls"].dropna()
    if s.empty:
        return np.nan
    return float(s.iloc[-1]) if s.is_monotonic_increasing else float(s.sum())


def training_summary() -> pd.DataFrame:
    rows = []
    val = load_validation()
    for k in RL_KEYS:
        df = load_episodes(k)
        if df is None or df.empty:
            continue
        v = val[val.algo == k]
        rows.append({
            "key": k, "Algorithm": k.upper() if k != "reinforce" else "REINFORCE",
            "Episodes": int(len(df)),
            "Training time (min)": float(df["elapsed_s"].dropna().iloc[-1]) / 60 if df["elapsed_s"].notna().any() else np.nan,
            "Classifier calls": _total_calls(df),
            "Mean steps / episode": float(df["steps"].mean()) if df["steps"].notna().any() else np.nan,
            "Last-10 mean reward": float(df["reward"].tail(10).mean()) if df["reward"].notna().any() else np.nan,
            "Best validation acc (%)": float(v.val_acc.max()) if not v.empty else np.nan,
            "Last validation acc (%)": float(v.val_acc.iloc[-1]) if not v.empty else np.nan,
        })
    return pd.DataFrame(rows)
