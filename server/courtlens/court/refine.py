"""Snap clicked court keypoints to the nearest white-line intersection.

Court lines are bright, thin, and locally straight. Around a rough click we
threshold bright pixels, Hough-fit the two dominant line directions, and
return their intersection. Used to polish human clicks (and, later, model
proposals) before calibration.
"""

import cv2
import numpy as np

ROI = 40  # half-size of the search window, px
MIN_LINE_SEPARATION_DEG = 15.0


def _dominant_lines(mask: np.ndarray) -> list[tuple[float, float]]:
    """Hough lines clustered by angle; returns up to 2 (rho, theta) lines."""
    lines = cv2.HoughLines(mask, 1, np.pi / 180, threshold=18)
    if lines is None:
        return []
    chosen: list[tuple[float, float]] = []
    for rho, theta in lines.reshape(-1, 2):
        if all(
            min(abs(theta - t), np.pi - abs(theta - t))
            > np.deg2rad(MIN_LINE_SEPARATION_DEG)
            for _, t in chosen
        ):
            chosen.append((float(rho), float(theta)))
        if len(chosen) == 2:
            break
    return chosen


def _intersect(l1: tuple[float, float], l2: tuple[float, float]) -> np.ndarray | None:
    (r1, t1), (r2, t2) = l1, l2
    a = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    b = np.array([r1, r2])
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    return np.linalg.solve(a, b)


def snap_to_line_intersection(
    image_bgr: np.ndarray, point: tuple[float, float], roi: int = ROI
) -> tuple[float, float] | None:
    """Refined (u, v) near `point`, or None when no clean intersection found."""
    h, w = image_bgr.shape[:2]
    x, y = int(round(point[0])), int(round(point[1]))
    x0, y0 = max(x - roi, 0), max(y - roi, 0)
    patch = image_bgr[y0 : min(y + roi, h), x0 : min(x + roi, w)]
    if patch.size == 0:
        return None

    # Whiteness = bright AND unsaturated = high MIN channel. White has all
    # channels high; any colored surface (clay, grass, blue padel court)
    # has at least one low channel. (The old blue-channel score was blind
    # on blue courts, where blue saturates everywhere.)
    score = patch.min(axis=2).astype(np.float32)
    thr = max(140.0, float(score.mean() + 1.5 * score.std()))
    mask = (score >= thr).astype(np.uint8) * 255
    if mask.sum() < 15 * 255:
        return None

    lines = _dominant_lines(mask)
    if len(lines) < 2:
        return None
    p = _intersect(lines[0], lines[1])
    if p is None:
        return None
    px, py = float(p[0]), float(p[1])
    if not (0 <= px < patch.shape[1] and 0 <= py < patch.shape[0]):
        return None
    refined = (x0 + px, y0 + py)
    # refuse snaps that jump implausibly far from the click
    if np.hypot(refined[0] - point[0], refined[1] - point[1]) > roi * 0.9:
        return None
    return refined
