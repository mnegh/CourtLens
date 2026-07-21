"""Glow ball trail: comet tail over the last TRAIL_LEN track positions."""

import numpy as np
import cv2

TRAIL_LEN = 12  # frames of tail at 30 fps — scaled to the clip fps below
COLOR = (80, 220, 255)  # BGR: warm yellow
CORE_COLOR = (200, 250, 255)


class TrailDrawer:
    def __init__(
        self, points: list, segments: list, width: int, fps: float = 30.0
    ):
        self.points = points
        self.scale = width / 1920.0
        # constant real-time tail (~0.4 s), not a constant frame count
        self.trail_len = TRAIL_LEN * max(1, round(float(fps or 30.0) / 30.0))
        # frame -> segment start, to stop the tail from crossing segment breaks
        self.seg_start = {}
        for s, e in segments:
            for f in range(s, e + 1):
                self.seg_start[f] = s

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        if idx >= len(self.points) or self.points[idx] is None:
            return frame
        start = max(self.seg_start.get(idx, idx), idx - self.trail_len)
        tail = [
            self.points[f]
            for f in range(start, idx + 1)
            if f < len(self.points) and self.points[f] is not None
        ]
        if len(tail) < 2:
            return frame

        glow = np.zeros_like(frame)
        pts = np.array(tail, dtype=np.int32)
        n = len(pts)
        for i in range(1, n):
            a = i / n  # older -> thinner and dimmer
            thickness = max(1, int((2 + 8 * a) * self.scale))
            color = tuple(int(c * a) for c in COLOR)
            cv2.line(glow, tuple(pts[i - 1]), tuple(pts[i]), color, thickness,
                     cv2.LINE_AA)
        k = max(3, int(9 * self.scale) | 1)
        glow = cv2.GaussianBlur(glow, (k, k), 0)
        out = cv2.add(frame, glow)  # additive glow
        # bright core on the current ball position
        cx, cy = int(pts[-1][0]), int(pts[-1][1])
        cv2.circle(out, (cx, cy), max(2, int(5 * self.scale)), CORE_COLOR, -1,
                   cv2.LINE_AA)
        return out
