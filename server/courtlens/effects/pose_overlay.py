"""COCO-17 skeleton overlay per player, from the players.json artifact.

Players are sampled every STRIDE frames; each rendered frame uses the
nearest sample within the stride, so skeletons persist between samples
instead of blinking at 1/STRIDE duty cycle.
"""

import cv2
import numpy as np

# COCO keypoint index pairs (limbs), 0-based
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),        # arms
    (5, 6), (5, 11), (6, 12), (11, 12),     # torso
    (11, 13), (13, 15), (12, 14), (14, 16), # legs
    (0, 5), (0, 6),                          # neck-ish
]
MIN_SCORE = 1.0  # keypointrcnn score units, matches stroke_features
NEAR_COLOR = (90, 200, 90)   # BGR green — near-side player
FAR_COLOR = (220, 160, 60)   # BGR blue — far-side player
JOINT_COLOR = (240, 240, 240)


class PoseOverlay:
    def __init__(self, players: dict, net_y: float, width: int):
        self.stride = players.get("stride", 3)
        self.frames = {int(k): v for k, v in players["frames"].items()}
        self.net_y = net_y
        self.scale = width / 1920.0

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        # nearest sampled frame within the stride
        base = round(idx / self.stride) * self.stride
        persons = self.frames.get(base)
        if not persons:
            return frame
        th = max(1, int(3 * self.scale))
        rad = max(2, int(4 * self.scale))
        for p in persons:
            kps = p.get("kps")
            if not kps:
                continue
            k = np.array(kps)
            ok = k[:, 2] >= MIN_SCORE
            color = (NEAR_COLOR if p["feet_court"][1] < self.net_y
                     else FAR_COLOR)
            for a, b in SKELETON:
                if ok[a] and ok[b]:
                    cv2.line(frame, (int(k[a, 0]), int(k[a, 1])),
                             (int(k[b, 0]), int(k[b, 1])), color, th,
                             cv2.LINE_AA)
            for j in range(17):
                if ok[j]:
                    cv2.circle(frame, (int(k[j, 0]), int(k[j, 1])), rad,
                               JOINT_COLOR, -1, cv2.LINE_AA)
        return frame
