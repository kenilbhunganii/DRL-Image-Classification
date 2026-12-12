"""Pillow drawing helpers for the prediction overlay (the actual window chosen by the backend, nothing synthetic)."""
from __future__ import annotations

import io
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from components.cards import MODEL_COLORS


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _dashed_rect(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], color: str, width: int, dash: int) -> None:
    x0, y0, x1, y1 = box
    for x in range(x0, x1, dash * 2):
        d.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        d.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, dash * 2):
        d.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        d.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def draw_prediction(image: Image.Image, model_key: str, label: str, confidence: float,
                    best: Optional[Tuple[int, int, int]] = None, initial: Optional[Tuple[int, int, int]] = None) -> Image.Image:
    """Whole-image models get a frame around the full image; RL models get the selected window (solid) and the start window (dashed)."""
    im = image.convert("RGB").copy()
    w, h = im.size
    d = ImageDraw.Draw(im)
    color = MODEL_COLORS.get(model_key, "#4FD1A5")
    lw = max(2, round(min(w, h) / 160))
    fs = max(13, round(min(w, h) / 24))
    if best is None:
        box = (lw // 2, lw // 2, w - 1 - lw // 2, h - 1 - lw // 2)
    else:
        x, y, s = best
        box = (x, y, x + s - 1, y + s - 1)
        if initial and tuple(initial) != tuple(best):
            ix, iy, isd = initial
            _dashed_rect(d, (ix, iy, ix + isd - 1, iy + isd - 1), "#E4E4E7", max(1, lw - 1), max(6, lw * 4))
    d.rectangle((box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1), outline="#0B0B0C", width=lw + 2)   # dark halo keeps the frame visible on any image
    d.rectangle(box, outline=color, width=lw)
    text = f"{label.title()}: {confidence * 100:.0f}%"
    f = _font(fs)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    tw, th = r - l, b - t
    pad = max(4, fs // 3)
    ty0 = max(0, box[1] - th - 2 * pad)
    d.rectangle((box[0], ty0, box[0] + tw + 2 * pad, ty0 + th + 2 * pad), fill=color)
    d.text((box[0] + pad - l, ty0 + pad - t), text, fill="#04130C", font=f)
    return im


def to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
