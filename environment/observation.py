"""Observation window geometry. The window is a square (x, y, side) that is always kept inside the image."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from classifiers.dataset import resize_uint8

UP, DOWN, LEFT, RIGHT, SHRINK, SELECT = range(6)
ACTION_NAMES = ["up", "down", "left", "right", "shrink", "select"]


@dataclass
class Window:
    x: int
    y: int
    side: int

    def copy(self) -> "Window":
        return Window(self.x, self.y, self.side)

    def as_tuple(self):
        return (self.x, self.y, self.side)


def clamp(w: Window, H: int, W: int) -> Window:
    w.side = int(max(1, min(w.side, H, W)))
    w.x = int(min(max(w.x, 0), W - w.side)); w.y = int(min(max(w.y, 0), H - w.side))
    return w


def initial_window(H: int, W: int, start_frac: float) -> Window:
    side = int(round(min(H, W) * start_frac))
    return clamp(Window((W - side) // 2, (H - side) // 2, side), H, W)


def apply_action(w: Window, a: int, H: int, W: int, move_frac: float, shrink_factor: float, min_side: int) -> Window:
    """Return a new window after a move/shrink action (SELECT leaves it unchanged). Never leaves the image."""
    n = w.copy(); step = max(1, int(round(min(H, W) * move_frac)))
    if a == UP: n.y -= step
    elif a == DOWN: n.y += step
    elif a == LEFT: n.x -= step
    elif a == RIGHT: n.x += step
    elif a == SHRINK:
        new_side = max(min_side, int(round(w.side * shrink_factor)))
        cx, cy = w.x + w.side / 2, w.y + w.side / 2          # shrink around the centre
        n.side = new_side; n.x = int(round(cx - new_side / 2)); n.y = int(round(cy - new_side / 2))
    return clamp(n, H, W)


def crop_resize(img: np.ndarray, w: Window, out: int = 224) -> np.ndarray:
    return resize_uint8(img[w.y:w.y + w.side, w.x:w.x + w.side], out)
