"""Minimap picture-in-picture: top-down court with recent bounces.

A rounded glass panel in the corner holds the court (rendered 3x and
downsampled for crisp lines; net emphasized). Each floor bounce lands
with a ripple, then its dot fades over FADE_SEC so the map tells the
story of the last few shots instead of accumulating a whole match. Shows
a margin around the court so out bounces are visible; tennis bounces are
colored by call: in (yellow), doubles alley (amber), out (red).
"""

import cv2
import numpy as np

from courtlens.effects.style import (
    AMBER, ERROR, FLOOR, PANEL, PANEL_EDGE, blit, hex_bgr, panel_sprite,
    ui_scale,
)

COURT_BG = hex_bgr("#27301f")
LINE = hex_bgr("#c9ccc0")
NET = hex_bgr("#e9ebe2")
DOT_IN = FLOOR
DOT_ALLEY = AMBER
DOT_OUT = ERROR
PIP_W_FRAC = 0.115  # of a 1080p frame width (court + margin, no padding)
MARGIN_M = 2.0  # meters of surroundings shown around the court
LINE_EPS = 0.05  # on the line counts as in
TENNIS_ALLEY = 1.372
RIPPLE_SEC = 0.7
FADE_SEC = 9.0  # a bounce dot dims to MIN_ALPHA over this long, then drops
MIN_ALPHA = 0.3
SS = 3  # supersampling for the static court
SHIFT = 4
ONE = 1 << SHIFT


class MinimapPip:
    def __init__(self, spec_lines: list, court_w: float, court_l: float,
                 bounces: list[dict], frame_w: int, frame_h: int,
                 sport: str = "padel", fps: float = 30.0):
        """bounces: [{frame, court_x, court_y}]. Pre-renders the static court."""
        self.bounces = sorted(
            (b for b in bounces if b.get("court_x") is not None),
            key=lambda b: b["frame"],
        )
        self.sport = sport
        self.court_w, self.court_l = court_w, court_l
        s = ui_scale((frame_h, frame_w))
        self.s = s
        fps = float(fps or 30.0)
        self.ripple = RIPPLE_SEC * fps
        self.fade = FADE_SEC * fps

        full_w, full_l = court_w + 2 * MARGIN_M, court_l + 2 * MARGIN_M
        pip_w = int(1920 * PIP_W_FRAC * s)
        pip_h = int(pip_w * (full_l / full_w))
        self.size = (pip_w, pip_h)
        self.sx, self.sy = pip_w / full_w, pip_h / full_l
        pad = max(4, int(10 * s))
        shadow = max(2, int(8 * s))
        off = shadow * 2

        base = panel_sprite(pip_w + 2 * pad, pip_h + 2 * pad, max(4, int(12 * s)),
                            PANEL, 0.84, PANEL_EDGE, shadow).copy()
        court = self._court(spec_lines, pip_w, pip_h, s)
        cx, cy = off + pad, off + pad
        region = base[cy : cy + pip_h, cx : cx + pip_w]
        a = court[..., 3:4].astype(np.float32) / 255
        region[..., :3] = (region[..., :3] * (1 - a) + court[..., :3] * a).astype(np.uint8)
        region[..., 3] = np.maximum(region[..., 3], court[..., 3])
        self.base = base
        self.court_origin = (cx, cy)

        margin = int(28 * s)
        self.pos = (frame_w - margin - (pip_w + 2 * pad) - off,
                    frame_h - margin - (pip_h + 2 * pad) - off)

    def _court(self, spec_lines, pip_w, pip_h, s) -> np.ndarray:
        W, H = pip_w * SS, pip_h * SS
        img = np.zeros((H, W, 4), np.uint8)
        p = lambda x, y: tuple(int(v * SS * ONE) for v in self._pxf(x, y))
        x0, y0 = p(0, self.court_l)
        x1, y1 = p(self.court_w, 0)
        cv2.rectangle(img, (x0, y0), (x1, y1), (*COURT_BG, 235), -1,
                      cv2.LINE_AA, SHIFT)
        lw = max(1, int(round(1.4 * s * SS)))
        net_y = self.court_l / 2
        for a, b in spec_lines:
            if a[2] != 0 or b[2] != 0:  # ground lines only
                continue
            is_net = abs(a[1] - net_y) < 1e-6 and abs(b[1] - net_y) < 1e-6
            cv2.line(img, p(a[0], a[1]), p(b[0], b[1]),
                     (*(NET if is_net else LINE), 255 if is_net else 215),
                     lw * (2 if is_net else 1), cv2.LINE_AA, SHIFT)
        return cv2.resize(img, (pip_w, pip_h), interpolation=cv2.INTER_AREA)

    def _pxf(self, x: float, y: float) -> tuple[float, float]:
        # Camera side (y=0) at the bottom: court coords are right-handed
        # (x = camera's right), so drawing y downward would mirror the court
        # left/right vs the video.
        return ((x + MARGIN_M) * self.sx, (self.court_l - y + MARGIN_M) * self.sy)

    def _px(self, x: float, y: float) -> tuple[int, int]:
        fx, fy = self._pxf(x, y)
        return int(fx), int(fy)

    def _dot_color(self, x: float, y: float) -> tuple[int, int, int]:
        if self.sport != "tennis":
            return DOT_IN
        if (x < -LINE_EPS or x > self.court_w + LINE_EPS
                or y < -LINE_EPS or y > self.court_l + LINE_EPS):
            return DOT_OUT
        if x < TENNIS_ALLEY - LINE_EPS or x > self.court_w - TENNIS_ALLEY + LINE_EPS:
            return DOT_ALLEY
        return DOT_IN

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        # static panel once, then the (opaque) dots straight onto the frame
        blit(frame, self.base, *self.pos)
        ox = self.court_origin[0] + self.pos[0]
        oy = self.court_origin[1] + self.pos[1]
        s = self.s
        for b in self.bounces:
            age = idx - b["frame"]
            if age < 0:
                break
            if age > self.fade:
                continue
            x, y = b["court_x"], b["court_y"]
            # clamp far-out artifacts to the visible margin
            x = min(max(x, -MARGIN_M + 0.2), self.court_w + MARGIN_M - 0.2)
            y = min(max(y, -MARGIN_M + 0.2), self.court_l + MARGIN_M - 0.2)
            color = self._dot_color(b["court_x"], b["court_y"])
            fx, fy = self._pxf(x, y)
            c = (int((fx + ox) * ONE), int((fy + oy) * ONE))
            k = max(MIN_ALPHA, 1 - age / self.fade)
            col = tuple(int(bg + (v - bg) * k) for v, bg in zip(color, COURT_BG))
            r = (3.2 if color == DOT_OUT else 2.6) * max(1.0, s * 1.6)
            if age < self.ripple:
                t = age / self.ripple
                e = 1 - (1 - t) ** 3
                rr = r + 12 * max(1.0, s * 1.6) * e
                ring = tuple(int(bg + (v - bg) * (1 - t)) for v, bg in
                             zip(color, COURT_BG))
                cv2.circle(frame, c, int(rr * ONE), ring,
                           max(1, int(2 * s)), cv2.LINE_AA, SHIFT)
                r *= 1 + 0.6 * (1 - e)  # lands big, settles
            cv2.circle(frame, c, int((r + 1) * ONE), PANEL, -1, cv2.LINE_AA,
                       SHIFT)
            cv2.circle(frame, c, int(r * ONE), col, -1, cv2.LINE_AA, SHIFT)
        return frame
