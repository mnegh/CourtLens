"""Shared look for the burned-in effects: palette, fonts, sprites, easing.

Colors mirror the web app's CSS variables so the rendered video and the
analysis UI read as one product (hit = blue, floor bounce = yellow, wall
bounce = orange, near = green, far = blue, lime accent). Everything is BGR.

Text and panels are rasterized once with Pillow (Barlow, bundled under
fonts/, SIL OFL) into premultiplied BGRA sprites and cached, so per-frame
work is a small ROI alpha blend, never a full-frame pass.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

FONT_DIR = Path(__file__).parent / "fonts"
FONTS = {
    "cond_bold": "BarlowCondensed-Bold.ttf",
    "cond": "BarlowCondensed-SemiBold.ttf",
    "sans": "Barlow-SemiBold.ttf",
}


def hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


# web/src/styles.css :root
PANEL = hex_bgr("#10120d")
PANEL_EDGE = hex_bgr("#2a2e24")
TEXT = hex_bgr("#e9ebe2")
MUTED = hex_bgr("#969b8c")
DIM = hex_bgr("#6b7062")
ACCENT = hex_bgr("#d4f53a")
NEAR = hex_bgr("#3ecf6e")
FAR = hex_bgr("#5a8dee")
HIT = hex_bgr("#5aa9ff")
FLOOR = hex_bgr("#ffd84d")
WALL = hex_bgr("#ff9838")
ERROR = hex_bgr("#ff5a5a")
AMBER = hex_bgr("#ffb020")
INK = hex_bgr("#0e0f0c")

EVENT_COLORS = {"hit": HIT, "floor_bounce": FLOOR, "wall_bounce": WALL}


# --- easing -----------------------------------------------------------------

def clamp01(t: float) -> float:
    return 0.0 if t < 0 else 1.0 if t > 1 else t


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1 - (1 - t) ** 3


def ease_out_back(t: float, s: float = 1.7) -> float:
    t = clamp01(t) - 1
    return 1 + t * t * ((s + 1) * t + s)


def envelope(age: float, dur: float, fade_in: float, fade_out: float) -> float:
    """0->1 over fade_in, hold, 1->0 over the last fade_out (all in frames)."""
    if age < 0 or age >= dur:
        return 0.0
    a = ease_out_cubic(age / fade_in) if fade_in > 0 else 1.0
    b = clamp01((dur - age) / fade_out) if fade_out > 0 else 1.0
    return min(a, b * b * (3 - 2 * b))  # smoothstep tail


# --- sprites ----------------------------------------------------------------

@lru_cache(maxsize=64)
def font(name: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / FONTS[name]), max(6, int(px)))


def _to_bgra(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])


def _rgba(c: tuple[int, int, int], a: float = 1.0) -> tuple[int, int, int, int]:
    return (c[2], c[1], c[0], int(round(255 * a)))


def text_size(text: str, fname: str, px: int) -> tuple[int, int, int]:
    """(advance width, cap-box height, top offset) for layout."""
    f = font(fname, px)
    l, t, r, b = f.getbbox(text)
    return r - l, b - t, t


@lru_cache(maxsize=512)
def panel_sprite(
    w: int, h: int, radius: int, fill: tuple[int, int, int],
    fill_alpha: float = 0.82, edge: tuple[int, int, int] | None = None,
    shadow: int = 0, stripe: tuple[int, int, int] | None = None,
    stripe_w: int = 0,
) -> np.ndarray:
    """Rounded panel (optional hairline edge, left color stripe, soft drop
    shadow) as a BGRA sprite. Supersampled 3x for clean corners."""
    ss = 3
    pad = shadow * 2
    W, H = (w + 2 * pad) * ss, (h + 2 * pad) * ss
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    box = [pad * ss, pad * ss, (pad + w) * ss - 1, (pad + h) * ss - 1]
    d.rounded_rectangle(box, radius * ss, fill=_rgba(fill, fill_alpha),
                        outline=_rgba(edge, 0.9) if edge else None,
                        width=ss if edge else 0)
    if stripe and stripe_w > 0:
        # color bar on the left edge, clipped to the rounded corners
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).rounded_rectangle(box, radius * ss, fill=255)
        bar = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(bar).rectangle(
            [box[0], box[1], box[0] + stripe_w * ss, box[3]], fill=_rgba(stripe)
        )
        bar.putalpha(ImageChops.multiply(bar.getchannel("A"), mask))
        img = Image.alpha_composite(img, bar)
    out = _to_bgra(img.resize((w + 2 * pad, h + 2 * pad), Image.LANCZOS))
    if shadow:
        a = out[..., 3].astype(np.float32)
        sh = np.zeros_like(a)
        dy = max(1, shadow // 2)
        sh[dy:, :] = a[:-dy, :]
        sh = cv2.GaussianBlur(sh, (0, 0), shadow * 0.8) * 0.55
        bgra = np.zeros_like(out, dtype=np.float32)
        fa = a / 255.0
        bgra[..., :3] = out[..., :3] * fa[..., None]
        bgra[..., 3] = a + sh * (1 - fa)
        rgb = np.where(bgra[..., 3:4] > 0, bgra[..., :3] * 255.0
                       / np.maximum(bgra[..., 3:4], 1), 0)
        out = np.dstack([rgb, bgra[..., 3]]).clip(0, 255).astype(np.uint8)
    return out


def draw_text(sprite: np.ndarray, text: str, fname: str, px: int,
              color: tuple[int, int, int], x: int, y_top: int,
              anchor: str = "lt") -> None:
    """Render text into a BGRA sprite in place (straight alpha over)."""
    rgba = Image.fromarray(sprite[..., [2, 1, 0, 3]].copy(), "RGBA")
    layer = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((x, y_top), text, font=font(fname, px),
                               fill=_rgba(color), anchor=anchor)
    sprite[...] = _to_bgra(Image.alpha_composite(rgba, layer))


_BLEND_CACHE: dict[int, tuple] = {}


def _blend_parts(sprite: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous BGR + float32 alpha weights per sprite. Sprites are
    long-lived (lru-cached or held by a drawer), so this runs once each."""
    hit = _BLEND_CACHE.get(id(sprite))
    if hit is not None and hit[0] is sprite:
        return hit[1], hit[2]
    if len(_BLEND_CACHE) > 512:
        _BLEND_CACHE.clear()
    bgr = np.ascontiguousarray(sprite[..., :3])
    w = sprite[..., 3].astype(np.float32) / 255.0
    _BLEND_CACHE[id(sprite)] = (sprite, bgr, w)
    return bgr, w


def blit(frame: np.ndarray, sprite: np.ndarray, x: int, y: int,
         opacity: float = 1.0) -> None:
    """Alpha-composite a BGRA sprite onto frame at (x, y), clipped."""
    if opacity <= 0.003:
        return
    H, W = frame.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    bgr, wt = _blend_parts(sprite)
    sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a = wt[sl] if opacity >= 0.997 else wt[sl] * np.float32(opacity)
    roi = frame[y0:y1, x0:x1]
    roi[...] = cv2.blendLinear(bgr[sl], roi, a, 1.0 - a)


def add_glow(frame: np.ndarray, layer: np.ndarray, x: int, y: int) -> None:
    """Additively blend a BGR layer (black = transparent) at (x, y), clipped."""
    H, W = frame.shape[:2]
    h, w = layer.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    cv2.add(roi, layer[y0 - y : y1 - y, x0 - x : x1 - x], dst=roi)


def ui_scale(shape: tuple) -> float:
    """Overlay scale from the frame's short side (1.0 at 1080p), so
    portrait clips get the same-size UI as landscape ones."""
    return min(shape[0], shape[1]) / 1080.0


def scaled(c: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, v * k))) for v in c)
