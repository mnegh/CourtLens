"""Trajectory-window features for the learned event classifier.

Shared by training (TrackNet ground-truth trajectories) and inference (our
tracked points_raw), so the representation cannot drift between the two.
Features are normalized by image width and use NaN for missing frames —
LightGBM handles NaN natively.
"""

import numpy as np

WINDOW = 5  # steps each side (one step = one frame at REF_FPS)
CLASSES = ("none", "hit", "bounce")
# Training footage (TrackNet, PT100) is ~30 fps, so the model knows
# velocities as px-per-1/30s and a window spanning ~0.33 s. Higher-fps
# clips pass step=round(fps/REF_FPS): points are sampled every `step`
# frames and velocities stay raw per-step displacement, which reproduces
# training-scale magnitudes and real-time span (same argument as the
# stroke-model scaling in strokes.py).
REF_FPS = 30.0


def feature_names() -> list[str]:
    names = []
    for k in range(-WINDOW, WINDOW):
        names += [f"vx_{k}", f"vy_{k}", f"speed_{k}"]
    names += [
        "dvx_prepost", "dvy_prepost", "dspeed_prepost",
        "angle_change_center", "vy_sign_flip", "vx_sign_flip",
        "min_speed_center", "acc_peak",
    ]
    return names


def window_features(
    points: list, f: int, width: float, step: int = 1
) -> np.ndarray | None:
    """Feature vector for frame f, or None when the center is untracked.

    points: per-frame [x, y] or None (image px). width: frame width for
    normalization. step: frames per feature step (round(fps/REF_FPS)).
    """
    if f - WINDOW * step < 0 or f + WINDOW * step >= len(points):
        return None
    if points[f] is None:
        return None
    w = float(width)

    # per-step velocities across the window (NaN where either end is missing)
    vs = np.full((2 * WINDOW, 3), np.nan)
    for i, k in enumerate(range(-WINDOW, WINDOW)):
        a, b = points[f + k * step], points[f + (k + 1) * step]
        if a is not None and b is not None:
            vx = (b[0] - a[0]) / w
            vy = (b[1] - a[1]) / w
            vs[i] = (vx, vy, np.hypot(vx, vy))

    pre = vs[:WINDOW]
    post = vs[WINDOW:]
    def mean_observed(values):
        count = np.isfinite(values).sum(axis=0)
        return np.divide(np.nansum(values, axis=0), count,
                         out=np.full(3, np.nan), where=count > 0)
    pre_m, post_m = mean_observed(pre), mean_observed(post)
    aggregates = post_m - pre_m  # (dvx, dvy, dspeed)

    # direction change right at the center
    v_in, v_out = vs[WINDOW - 1, :2], vs[WINDOW, :2]
    if not (np.any(np.isnan(v_in)) or np.any(np.isnan(v_out))):
        na, nb = np.linalg.norm(v_in), np.linalg.norm(v_out)
        cosang = float(np.dot(v_in, v_out) / (na * nb)) if na > 1e-9 and nb > 1e-9 else 1.0
        angle_change = float(np.arccos(np.clip(cosang, -1, 1)))
        vy_flip = float(v_in[1] > 0 > v_out[1])
        vx_flip = float(v_in[0] * v_out[0] < 0)
    else:
        angle_change = vy_flip = vx_flip = np.nan

    speeds = vs[:, 2]
    center_speeds = speeds[WINDOW - 1 : WINDOW + 1]
    with np.errstate(invalid="ignore"):
        min_speed = np.nanmin(center_speeds) if not np.all(np.isnan(center_speeds)) else np.nan
        dv = np.diff(vs[:, :2], axis=0)
        acc = np.hypot(dv[:, 0], dv[:, 1])
        acc_peak = np.nanmax(acc) if not np.all(np.isnan(acc)) else np.nan

    return np.concatenate([
        vs.ravel(),
        aggregates,
        [angle_change, vy_flip, vx_flip, min_speed, acc_peak],
    ])
