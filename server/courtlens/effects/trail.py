"""Ball comet trail: a smoothed, tapered, two-layer glow over the last
TRAIL_SEC of track positions, plus a highlight on the live ball.

The tail is a Catmull-Rom spline through the tracked points (no polyline
kinks at low fps), drawn as a wide soft halo in the accent color under a
thin hot core. All compositing happens inside the tail's bounding box, so
cost scales with the trail, not the frame.
"""

import cv2
import numpy as np

from courtlens.effects.style import ACCENT, add_glow, scaled, ui_scale

TRAIL_SEC = 0.4  # constant real-time tail across clip frame rates
CORE = (215, 250, 255)  # BGR: warm white
SUBDIV = 5  # spline samples per tracked span
SHIFT = 4  # cv2 sub-pixel bits
ONE = 1 << SHIFT


def catmull_rom(pts: np.ndarray, sub: int = SUBDIV) -> np.ndarray:
    """Uniform Catmull-Rom spline through pts (passes through every point)."""
    if len(pts) < 3:
        return pts
    p = np.vstack([pts[:1] * 2 - pts[1:2], pts, pts[-1:] * 2 - pts[-2:-1]])
    t = np.linspace(0, 1, sub, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1:])
    return np.vstack(out)


class TrailDrawer:
    def __init__(
        self, points: list, segments: list, width: int, fps: float = 30.0
    ):
        self.points = points
        self.scale = width / 1920.0
        self.trail_len = max(4, round(TRAIL_SEC * float(fps or 30.0)))
        # frame -> segment start, to stop the tail from crossing segment breaks
        self.seg_start = {}
        for s, e in segments:
            for f in range(s, e + 1):
                self.seg_start[f] = s

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        self.scale = ui_scale(frame.shape)
        if idx >= len(self.points) or self.points[idx] is None:
            return frame
        start = max(self.seg_start.get(idx, idx), idx - self.trail_len)
        tail = [
            self.points[f]
            for f in range(start, idx + 1)
            if f < len(self.points) and self.points[f] is not None
        ]
        s = self.scale
        head = np.asarray(tail[-1], dtype=np.float64)
        dense = catmull_rom(np.asarray(tail, dtype=np.float64))

        margin = int(40 * s) + 8
        lo = np.floor(dense.min(axis=0)).astype(int) - margin
        hi = np.ceil(dense.max(axis=0)).astype(int) + margin
        w, h = int(hi[0] - lo[0]), int(hi[1] - lo[1])
        halo = np.zeros((h, w, 3), np.uint8)
        core = np.zeros((h, w, 3), np.uint8)
        local = ((dense - lo) * ONE).astype(np.int32)

        n = len(local)
        for i in range(1, n):
            t = i / (n - 1)  # 0 = oldest, 1 = newest
            e = t ** 1.5
            a, b = tuple(local[i - 1]), tuple(local[i])
            cv2.line(halo, a, b, scaled(ACCENT, 0.75 * e),
                     max(1, int((4 + 16 * e) * s)), cv2.LINE_AA, SHIFT)
            cv2.line(core, a, b, scaled(CORE, 0.25 + 0.75 * e),
                     max(1, int((1.5 + 4.5 * e) * s)), cv2.LINE_AA, SHIFT)

        # live ball: soft accent bloom + bright pip
        c = tuple(((head - lo) * ONE).astype(np.int32))
        cv2.circle(halo, c, int(16 * s * ONE), scaled(ACCENT, 0.9), -1,
                   cv2.LINE_AA, SHIFT)
        cv2.circle(core, c, int(5.5 * s * ONE), CORE, -1, cv2.LINE_AA, SHIFT)

        halo = cv2.GaussianBlur(halo, (0, 0), max(1.0, 7 * s))
        core = cv2.GaussianBlur(core, (0, 0), max(0.6, 1.1 * s))
        add_glow(frame, cv2.add(halo, core), int(lo[0]), int(lo[1]))
        return frame
