"""Minimap picture-in-picture: top-down court with bounce dots so far.

Shows a margin around the court so out bounces are visible; tennis bounces
are colored by call: in (yellow), doubles alley (amber), out (red).
"""

import cv2
import numpy as np

SURROUND_BG = (28, 46, 11)  # BGR: darker green outside the lines
COURT_BG = (45, 90, 45)
LINE = (240, 240, 240)
DOT_IN = (60, 210, 255)
DOT_ALLEY = (63, 157, 255)
DOT_OUT = (94, 77, 255)
PIP_W_FRAC = 0.10  # of frame width
PIP_OPACITY = 0.85
MARGIN_M = 2.0  # meters of surroundings shown around the court
LINE_EPS = 0.05  # on the line counts as in
TENNIS_ALLEY = 1.372


class MinimapPip:
    def __init__(self, spec_lines: list, court_w: float, court_l: float,
                 bounces: list[dict], frame_w: int, frame_h: int,
                 sport: str = "padel"):
        """bounces: [{frame, court_x, court_y}]. Pre-renders the static court."""
        self.bounces = [b for b in bounces if b.get("court_x") is not None]
        self.sport = sport
        self.court_w, self.court_l = court_w, court_l
        full_w, full_l = court_w + 2 * MARGIN_M, court_l + 2 * MARGIN_M
        pip_w = int(frame_w * PIP_W_FRAC)
        pip_h = int(pip_w * (full_l / full_w))
        self.size = (pip_w, pip_h)
        self.margin_px = int(0.015 * frame_w)
        self.pos = (frame_w - pip_w - self.margin_px,
                    frame_h - pip_h - self.margin_px)
        self.sx, self.sy = pip_w / full_w, pip_h / full_l

        base = np.full((pip_h, pip_w, 3), SURROUND_BG, np.uint8)
        cv2.rectangle(
            base,
            self._px(0, 0), self._px(court_w, court_l),
            COURT_BG, -1,
        )
        for a, b in spec_lines:
            if a[2] == 0 and b[2] == 0:  # ground lines only
                cv2.line(base, self._px(a[0], a[1]), self._px(b[0], b[1]),
                         LINE, 1, cv2.LINE_AA)
        self.base = base

    def _px(self, x: float, y: float) -> tuple[int, int]:
        # Camera side (y=0) at the bottom: court coords are right-handed
        # (x = camera's right), so drawing y downward would mirror the court
        # left/right vs the video.
        return (
            int((x + MARGIN_M) * self.sx),
            int((self.court_l - y + MARGIN_M) * self.sy),
        )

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
        pip = self.base.copy()
        for b in self.bounces:
            if b["frame"] > idx:
                continue
            x, y = b["court_x"], b["court_y"]
            # clamp far-out artifacts to the visible margin
            x = min(max(x, -MARGIN_M + 0.2), self.court_w + MARGIN_M - 0.2)
            y = min(max(y, -MARGIN_M + 0.2), self.court_l + MARGIN_M - 0.2)
            color = self._dot_color(b["court_x"], b["court_y"])
            cv2.circle(pip, self._px(x, y), 4 if color == DOT_OUT else 3,
                       color, -1, cv2.LINE_AA)
        px, py = self.pos
        h, w = pip.shape[:2]
        roi = frame[py : py + h, px : px + w]
        frame[py : py + h, px : px + w] = cv2.addWeighted(
            roi, 1 - PIP_OPACITY, pip, PIP_OPACITY, 0
        )
        return frame
