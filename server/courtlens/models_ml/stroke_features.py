"""Pose-based stroke features, shared by training (THETIS) and inference.

Normalization: origin at the hip midpoint, scale by the torso length
(shoulder-mid to hip-mid). This removes camera distance and image position,
which is what lets close-range THETIS training transfer to small player
crops from court footage.
"""

import numpy as np

STROKE_CLASSES = ("forehand", "backhand", "volley", "serve", "ready_position")

# THETIS action-folder -> class group
THETIS_GROUPS = {
    "forehand_flat": "forehand",
    "forehand_openstands": "forehand",
    "forehand_slice": "forehand",
    "backhand": "backhand",
    "backhand2hands": "backhand",
    "backhand_slice": "backhand",
    "forehand_volley": "volley",
    "backhand_volley": "volley",
    "flat_service": "serve",
    "kick_service": "serve",
    "slice_service": "serve",
    "smash": "serve",
}

# ViTPose scores are calibrated 0-1; GT visibility rows use 0/1/2 so this
# threshold keeps labeled joints (vis >= 1) and drops unlabeled (0) either way
MIN_KP_SCORE = 0.3  # below -> NaN


def pose_features(kps: np.ndarray) -> np.ndarray | None:
    """17x3 keypoints -> normalized feature vector (NaN for low-conf joints)."""
    if kps is None:
        return None
    xy = kps[:, :2].astype(np.float64).copy()
    conf = kps[:, 2]
    l_hip, r_hip = xy[11], xy[12]
    l_sh, r_sh = xy[5], xy[6]
    hip_mid = (l_hip + r_hip) / 2
    sh_mid = (l_sh + r_sh) / 2
    torso = float(np.linalg.norm(sh_mid - hip_mid))
    if torso < 1e-3:
        return None
    norm = (xy - hip_mid) / torso
    norm[conf < MIN_KP_SCORE] = np.nan

    def ang(a, b, c):
        v1, v2 = norm[a] - norm[b], norm[c] - norm[b]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if np.any(np.isnan(v1)) or np.any(np.isnan(v2)) or n1 < 1e-6 or n2 < 1e-6:
            return np.nan
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))

    extras = [
        ang(5, 7, 9),   # left elbow angle
        ang(6, 8, 10),  # right elbow angle
        ang(7, 5, 11),  # left shoulder angle
        ang(8, 6, 12),  # right shoulder angle
        norm[9, 1],     # left wrist height (torso units, negative = above hips)
        norm[10, 1],    # right wrist height
        float(np.linalg.norm(norm[9] - norm[10]))
        if not (np.any(np.isnan(norm[9])) or np.any(np.isnan(norm[10])))
        else np.nan,    # wrist separation (two-handed backhand cue)
    ]
    return np.concatenate([norm.ravel(), extras])


def feature_dim() -> int:
    return 17 * 2 + 7
