"""Pose-based stroke features, shared by training (THETIS) and inference.

Normalization: origin at the hip midpoint, scale by the torso length
(shoulder-mid to hip-mid). This removes camera distance and image position,
which is what lets close-range THETIS training transfer to small player
crops from court footage.
"""

import numpy as np

STROKE_CLASSES = ("forehand", "backhand", "volley", "serve", "ready_position")

# Padel has its own model (trained on PadelTracker100, elevated fixed cam):
# overheads are a distinct "smash" class (bandeja/vibora fold into it at the
# source), there's no separate volley class in the source labels, and no
# serve class — the underhand padel serve is kinematically a low forehand
# (cross-match serve F1 was 0.05-0.16), and is_serve already comes from
# rally position, not pose.
PADEL_STROKE_CLASSES = ("forehand", "backhand", "smash", "ready_position")

# COCO left<->right joint swap for mirror augmentation
_MIRROR = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


def mirror_kps(kps: np.ndarray) -> np.ndarray:
    """Left-right flip: swap L/R joints and reflect x. The reflection axis
    is irrelevant — features are hip-centered downstream."""
    out = kps[list(_MIRROR)].copy()
    out[:, 0] = -out[:, 0]
    return out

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


# joints whose frame-to-frame motion carries the swing signature
_DELTA_JOINTS = (0, 5, 6, 7, 8, 9, 10)  # nose, shoulders, elbows, wrists


# delta spans (frames each side of the hit) fed to the padel model — a
# swing takes ~10 frames at 30 fps, so the wider span carries most signal
DELTA_SPANS = (1, 2)


def temporal_features(
    mid: np.ndarray, pairs: list[tuple[np.ndarray | None, np.ndarray | None]]
) -> np.ndarray | None:
    """Static pose of the middle frame + swing-direction deltas (padel
    model). `pairs` holds one (prev, next) pose pair per DELTA_SPANS entry;
    each yields torso-normalized displacements of nose/shoulders/elbows/
    wrists, NaN where a neighbour or joint is missing. Coordinates only need
    a consistent frame across the poses — translation cancels in the
    difference.
    """
    base = pose_features(mid)
    if base is None:
        return None
    l_hip, r_hip = mid[11, :2], mid[12, :2]
    l_sh, r_sh = mid[5, :2], mid[6, :2]
    torso = float(np.linalg.norm((l_sh + r_sh) / 2 - (l_hip + r_hip) / 2))
    blocks = [base]
    for prev, nxt in pairs:
        deltas = np.full(len(_DELTA_JOINTS) * 2, np.nan)
        if prev is not None and nxt is not None and torso > 1e-3:
            for k, j in enumerate(_DELTA_JOINTS):
                if prev[j, 2] >= MIN_KP_SCORE and nxt[j, 2] >= MIN_KP_SCORE:
                    deltas[2 * k: 2 * k + 2] = (nxt[j, :2] - prev[j, :2]) / torso
        blocks.append(deltas)
    return np.concatenate(blocks)


def temporal_feature_dim() -> int:
    return feature_dim() + len(DELTA_SPANS) * len(_DELTA_JOINTS) * 2


BALL_SPAN = 2  # frames each side used for ball approach/departure velocity
BALL_FEATURE_DIM = 10


def ball_features(
    mid: np.ndarray,
    b_prev: np.ndarray | None,
    b_mid: np.ndarray | None,
    b_next: np.ndarray | None,
) -> np.ndarray:
    """Ball-relative block appended to padel temporal features (worth
    +10-15 pts cross-match — the trajectory states what the pose can only
    imply: contact height, approach vs departure direction, and whether
    the ball actually deflected at this player at all).

    b_* are the ball's image positions at the middle frame and ±BALL_SPAN
    frames, in the same coordinate frame as `mid`; any may be None (track
    gaps -> NaN, LightGBM handles them natively). Layout: offset from hip
    (2), approach velocity (2), departure velocity (2), approach/departure
    speed (2), trajectory turn angle (1), nearest-wrist distance (1) — all
    torso-normalized.
    """
    out = np.full(BALL_FEATURE_DIM, np.nan)
    l_hip, r_hip = mid[11, :2], mid[12, :2]
    l_sh, r_sh = mid[5, :2], mid[6, :2]
    hip = (l_hip + r_hip) / 2
    torso = float(np.linalg.norm((l_sh + r_sh) / 2 - hip))
    if torso < 1e-3:
        return out
    if b_mid is not None:
        out[0:2] = (b_mid - hip) / torso
        ds = [
            float(np.linalg.norm(mid[j, :2] - b_mid)) / torso
            for j in (9, 10)
            if mid[j, 2] >= MIN_KP_SCORE
        ]
        if ds:
            out[9] = min(ds)
        if b_prev is not None:
            vb = (b_mid - b_prev) / (2 * torso)
            out[2:4] = vb
            out[6] = float(np.linalg.norm(vb))
        if b_next is not None:
            va = (b_next - b_mid) / (2 * torso)
            out[4:6] = va
            out[7] = float(np.linalg.norm(va))
        if b_prev is not None and b_next is not None \
                and out[6] > 1e-6 and out[7] > 1e-6:
            cosang = np.dot(out[2:4], out[4:6]) / (out[6] * out[7])
            out[8] = float(np.arccos(np.clip(cosang, -1, 1)))
    return out
