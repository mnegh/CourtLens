"""COCO-17 skeleton overlay per player, from the players.json artifact.

Players are sampled every STRIDE frames. Between two samples each player's
keypoints are linearly interpolated (matched by pid, else by nearest box),
so skeletons move smoothly instead of stepping at 1/STRIDE. Limbs are drawn
translucent over a dark outline to stay legible on any background without
hiding the player, and each identity gets a colored tag pill.
"""

from bisect import bisect_right
from functools import lru_cache

import cv2
import numpy as np

from courtlens.effects.style import (
    FAR, INK, NEAR, blit, draw_text, hex_bgr, panel_sprite, text_size,
    ui_scale,
)

# COCO keypoint index pairs (limbs), 0-based; the neck is drawn separately
# as nose -> mid-shoulder
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),        # arms
    (5, 6), (5, 11), (6, 12), (11, 12),     # torso
    (11, 13), (13, 15), (12, 14), (14, 16), # legs
]
MIN_SCORE = 0.3  # ViTPose 0-1 score units, matches stroke_features
NEAR_COLOR = NEAR  # side fallback for artifacts that predate player ids
FAR_COLOR = FAR
JOINT_COLOR = (245, 245, 245)
OPACITY = 0.72
# per-identity colors + tags (hues match the web minimap: green/teal for
# the near pair, blue/purple for the far pair)
PID_COLORS = {
    "near_a": hex_bgr("#3ecf6e"),
    "near_b": hex_bgr("#3ecfcf"),
    "far_a": hex_bgr("#5a8dee"),
    "far_b": hex_bgr("#c98bff"),
}
PID_TAGS = {"near_a": "N1", "near_b": "N2", "far_a": "F1", "far_b": "F2"}


@lru_cache(maxsize=16)
def tag_chip(tag: str, color: tuple, s: float) -> tuple[np.ndarray, int]:
    """Colored pill with a downward pointer; returns (sprite, margin)."""
    px = max(11, int(22 * s))
    tw, _, _ = text_size(tag, "cond_bold", px)
    h = max(14, int(28 * s))
    w = tw + 2 * max(5, int(10 * s))
    shadow = max(2, int(4 * s))
    off = shadow * 2
    body = panel_sprite(w, h, h // 2, color, 0.95, None, shadow)
    tip = max(3, int(6 * s))
    sp = np.zeros((body.shape[0] + tip, body.shape[1], 4), np.uint8)
    sp[: body.shape[0]] = body
    cx, y0 = off + w // 2, off + h - 1
    tri = np.array([[cx - tip, y0], [cx + tip, y0], [cx, y0 + tip]], np.int32)
    cv2.fillConvexPoly(sp, tri, (*color, 242), cv2.LINE_AA)
    draw_text(sp, tag, "cond_bold", px, INK, cx, off + h // 2, "mm")
    return sp, off


def _center(p: dict) -> np.ndarray | None:
    b = p.get("box")
    return None if not b else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _match(p: dict, cands: list[dict], max_d: float) -> dict | None:
    if p.get("pid"):
        return next((q for q in cands if q.get("pid") == p["pid"]), None)
    c = _center(p)
    if c is None:
        return None
    best, bd = None, max_d
    for q in cands:
        qc = _center(q)
        if qc is not None and not q.get("pid"):
            d = float(np.linalg.norm(qc - c))
            if d < bd:
                best, bd = q, d
    return best


def _lerp(a: dict, b: dict, w: float) -> dict:
    out = dict(a)
    ka, kb = np.asarray(a["kps"], float), np.asarray(b["kps"], float)
    k = ka * (1 - w) + kb * w
    k[:, 2] = np.minimum(ka[:, 2], kb[:, 2])  # a joint needs both samples
    out["kps"] = k
    if a.get("box") and b.get("box"):
        out["box"] = list(np.asarray(a["box"]) * (1 - w) + np.asarray(b["box"]) * w)
    return out


class PoseOverlay:
    def __init__(self, players: dict, net_y: float, width: int):
        self.stride = players.get("stride", 3)
        self.frames = {int(k): v for k, v in players["frames"].items()}
        self.keys = sorted(self.frames)
        self.net_y = net_y
        self.scale = width / 1920.0

    def _persons_at(self, idx: int) -> list[dict]:
        i = bisect_right(self.keys, idx)
        f0 = self.keys[i - 1] if i > 0 else None
        f1 = self.keys[i] if i < len(self.keys) else None
        if f0 == idx:
            return self.frames[f0]
        near0 = f0 is not None and idx - f0 <= self.stride
        near1 = f1 is not None and f1 - idx <= self.stride
        if near0 and near1:
            w = (idx - f0) / (f1 - f0)
            a, b = self.frames[f0], self.frames[f1]
            out = []
            for p in a:
                q = _match(p, b, 120 * self.scale) if p.get("kps") else None
                out.append(_lerp(p, q, w) if q and q.get("kps") else p)
            return out
        # one side only: nearest sample within the stride (no blinking)
        if near0 and (not near1 or idx - f0 <= f1 - idx):
            return self.frames[f0]
        return self.frames[f1] if near1 else []

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        self.scale = ui_scale(frame.shape)
        persons = [p for p in self._persons_at(idx) if p.get("kps") is not None]
        if not persons:
            return frame
        s = self.scale
        H, W = frame.shape[:2]

        drawn = []
        for p in persons:
            k = np.asarray(p["kps"], float)
            ok = k[:, 2] >= MIN_SCORE
            if ok.sum() < 3:
                continue
            pid = p.get("pid")
            fc = p.get("feet_court") or [0, 0]
            color = PID_COLORS.get(pid) or (
                NEAR_COLOR if fc[1] < self.net_y else FAR_COLOR
            )
            # stroke weight follows apparent player size: far players are
            # small, and full-weight limbs would bury them
            body_h = float(np.ptp(k[ok, 1]))
            size = float(np.clip(body_h / (420 * s), 0.45, 1.0))
            drawn.append((p, k, ok, color, size))
        if not drawn:
            return frame

        # translucent limbs: draw each player on a copy of their own ROI,
        # then blend (undrawn pixels are unchanged by the blend)
        ip = lambda v: (int(round(v[0])), int(round(v[1])))
        for _, k, ok, color, size in drawn:
            pts = k[ok, :2]
            m = int(12 * s) + 4
            x0 = int(max(0, np.floor(pts[:, 0].min()) - m))
            y0 = int(max(0, np.floor(pts[:, 1].min()) - m))
            x1 = int(min(W, np.ceil(pts[:, 0].max()) + m))
            y1 = int(min(H, np.ceil(pts[:, 1].max()) + m))
            if x1 <= x0 or y1 <= y0:
                continue
            roi = frame[y0:y1, x0:x1]
            over = roi.copy()
            th = max(1, int(round(3.2 * s * size)))
            rad = max(1, int(round(3.6 * s * size)))
            xy = k[:, :2] - (x0, y0)
            segs = [(xy[a], xy[b]) for a, b in SKELETON if ok[a] and ok[b]]
            if ok[0] and ok[5] and ok[6]:
                segs.append((xy[0], (xy[5] + xy[6]) / 2))
            for a, b in segs:
                cv2.line(over, ip(a), ip(b), INK,
                         th + max(2, int(3 * s * size)), cv2.LINE_AA)
            for a, b in segs:
                cv2.line(over, ip(a), ip(b), color, th, cv2.LINE_AA)
            for j in range(5, 17):  # body joints; face points add noise
                if ok[j]:
                    cv2.circle(over, ip(xy[j]), rad + 1, INK, -1, cv2.LINE_AA)
                    cv2.circle(over, ip(xy[j]), rad, JOINT_COLOR, -1,
                               cv2.LINE_AA)
            cv2.addWeighted(over, OPACITY, roi, 1 - OPACITY, 0, dst=roi)

        # identity tag above the player: the tracking made visible
        for p, _, _, color, _ in drawn:
            tag = PID_TAGS.get(p.get("pid"))
            box = p.get("box")
            if not (tag and box):
                continue
            sp, mg = tag_chip(tag, color, s)
            cx = int((box[0] + box[2]) / 2)
            top = int(box[1] - 6 * s)
            blit(frame, sp, cx - sp.shape[1] // 2, top - (sp.shape[0] - mg), 0.95)
        return frame
