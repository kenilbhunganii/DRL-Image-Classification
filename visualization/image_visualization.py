"""Original image with the window selected by an agent."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from classifiers.dataset import CLASSES
from environment.image_env import ImageRegionEnv


def plot_selected_windows(agents: Dict, clf, samples, env_cfg, cache, out: Path, n: int = 6) -> None:
    rows = len(agents); fig, axs = plt.subplots(rows, n, figsize=(2.6 * n, 2.7 * rows))
    for r, (name, ag) in enumerate(agents.items()):
        env = ImageRegionEnv(samples, clf, env_cfg, training=False, cache=cache, sequential=True)
        for i in range(n):
            obs, info = env.reset(options={"index": i * max(1, len(samples) // n)}); done = False
            while not done:
                obs, _, t, u, info = env.step(ag.act(obs, False)); done = t or u
            ax = axs[r][i]; ax.imshow(env.img); x, y, s = info["best_window"]
            ax.add_patch(patches.Rectangle((x, y), s, s, fill=False, edgecolor="red", lw=2))
            ax.set_title(f"{name}\ntrue {CLASSES[info['label']]} | pred {CLASSES[info['best_pred']]}", fontsize=7); ax.axis("off")
    fig.suptitle("Selected observation windows (red) on original images"); out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
