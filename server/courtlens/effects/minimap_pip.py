"""Minimap picture-in-picture: top-down court with bounce dots so far."""

import cv2
import numpy as np

COURT_BG = (45, 90, 45)
LINE = (240, 240, 240)
DOT = (60, 210, 255)
PIP_W_FRAC = 0.10  # of frame width
PIP_OPACITY = 0.85


class MinimapPip:
    def __init__(self, spec_lines: list, court_w: float, court_l: float,
                 bounces: list[dict], frame_w: int, frame_h: int):
        """bounces: [{frame, court_x, court_y}]. Pre-renders the static court."""
        self.bounces = [b for b in bounces if b.get("court_x") is not None]
        pip_w = int(frame_w * PIP_W_FRAC)
        pip_h = int(pip_w * (court_l / court_w))  # true court aspect
        self.size = (pip_w, pip_h)
        self.margin = int(0.015 * frame_w)
        self.pos = (frame_w - pip_w - self.margin, frame_h - pip_h - self.margin)
        self.sx, self.sy = pip_w / court_w, pip_h / court_l

        base = np.full((pip_h, pip_w, 3), COURT_BG, np.uint8)
        for a, b in spec_lines:
            if a[2] == 0 and b[2] == 0:  # ground lines only
                pa = (int(a[0] * self.sx), int(a[1] * self.sy))
                pb = (int(b[0] * self.sx), int(b[1] * self.sy))
                cv2.line(base, pa, pb, LINE, 1, cv2.LINE_AA)
        self.base = base

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        pip = self.base.copy()
        for b in self.bounces:
            if b["frame"] <= idx:
                cv2.circle(
                    pip,
                    (int(b["court_x"] * self.sx), int(b["court_y"] * self.sy)),
                    3, DOT, -1, cv2.LINE_AA,
                )
        x, y = self.pos
        h, w = pip.shape[:2]
        roi = frame[y : y + h, x : x + w]
        frame[y : y + h, x : x + w] = cv2.addWeighted(
            roi, 1 - PIP_OPACITY, pip, PIP_OPACITY, 0
        )
        return frame
