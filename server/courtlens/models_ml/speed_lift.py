"""Learned speed lifting for unanchored 3D shot fits.

When a shot's flight ends without a detected bounce/wall event there is
no hard 3D anchor, and the monocular physics fit rides the depth/speed
ambiguity (synthetic harness: median |err| ~28%, p90 ~81%, 15% of fits
rejected at the velocity bounds — scripts/eval_ball_speed.py). This
module regresses the launch speed from cues the least-squares fit cannot
weigh: the parallax decay of the ground-projected apparent speed over
the flight (apparent speed shrinks toward the true horizontal speed as
the ball descends), camera geometry (height, distance, view-ray vs
travel direction — depth-along-ray shots are the ambiguous ones), and
the raw fit's own outputs when it converged.

The regression target is log(speed_gt / homography_speed):
dimensionless, so it generalizes across camera mounts. Trained on
synthetic known-speed shots projected through the real calibrated
cameras (scripts/train_speed_lift.py, leave-one-camera-out protocol).
Features live here — shared by training and inference so the
representation cannot drift.
"""

from pathlib import Path

import numpy as np

from courtlens.config import WEIGHTS_DIR

MODEL_PATH = WEIGHTS_DIR / "speed_lift_lgbm.txt"
MIN_OBS = 8
SPEED_LO, SPEED_HI = 1.0, 45.0  # m/s clamp on the lifted estimate


def feature_names() -> list[str]:
    return [
        "n_obs", "flight_t", "v_homog", "v_start", "v_mid", "v_end",
        "r_end_start", "sp_slope", "curv_total", "straightness",
        "x0", "y0", "cam_h", "cam_dist", "cam_elev", "cos_view_travel",
        "px_per_m_start", "px_per_m_end", "img_speed_ratio",
        "fit_ok", "fit_speed", "fit_z0", "fit_elev", "fit_km", "fit_res",
    ]


def lift_features(
    img_pts: np.ndarray,
    frame_offsets: list,
    fps: float,
    mapper,
    pose: tuple,
    fit: dict | None,
    *, time_offsets_s=None,
) -> tuple[np.ndarray, float] | None:
    """-> (feature vector, homography speed m/s), or None when degenerate.

    img_pts: Nx2 observed track (image px); frame_offsets: frame index of
    each observation relative to the first; pose: (camera_matrix,
    dist_coeffs, rvec, tvec); fit: fit_shot() result or None.
    """
    import cv2

    img = np.asarray(img_pts, dtype=np.float64)
    if not np.isfinite(fps) or fps <= 0:
        return None
    t = (np.asarray(time_offsets_s, dtype=np.float64) if time_offsets_s is not None
         else np.asarray(frame_offsets, dtype=np.float64)/fps)
    n = len(img)
    if (n < 3 or img.shape != (n, 2) or not np.isfinite(img).all()
            or t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        return None
    court = mapper.to_court(img)
    dt = np.diff(t)
    dv = np.diff(court, axis=0) / dt[:, None]
    sp = np.linalg.norm(dv, axis=1)
    k3 = min(3, len(sp))
    v_start = float(sp[:k3].mean())
    v_end = float(sp[-k3:].mean())
    third = len(sp) // 3
    v_mid = float(sp[third: max(2 * third, third + 1)].mean())

    # Short initial ground-plane velocity feature. Preserve the trained
    # seven-observation definition while honoring elapsed observation time.
    m = min(7, n)
    a = np.vstack([t[:m] - t[0], np.ones(m)]).T
    sol, *_ = np.linalg.lstsq(a, court[:m], rcond=None)
    v_h = float(np.linalg.norm(sol[0]))
    if not np.isfinite(v_h) or v_h < 1e-3:
        return None

    tm = (t[:-1] + t[1:]) / 2
    slope = float(np.polyfit(tm, sp, 1)[0]) if len(sp) >= 3 else np.nan
    ang = np.arctan2(dv[:, 1], dv[:, 0])
    turn = (
        float(np.abs(np.diff(np.unwrap(ang))).sum()) if len(ang) >= 2 else np.nan
    )
    chord = float(np.linalg.norm(court[-1] - court[0]))
    arclen = float(np.linalg.norm(np.diff(court, axis=0), axis=1).sum())
    straight = chord / max(arclen, 1e-9)

    k_mat, _dist, rvec, tvec = pose
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = -r.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    horiz = court[0] - cam[:2]
    d0 = float(np.linalg.norm(horiz))
    elev = float(np.arctan2(cam[2] - 1.0, max(d0, 1e-6)))
    vdir = sol[0] / max(np.linalg.norm(sol[0]), 1e-9)
    view = horiz / max(d0, 1e-9)
    cos_vt = float(np.dot(view, vdir))

    dimg = np.linalg.norm(np.diff(img, axis=0), axis=1) / dt
    isp_start = float(dimg[:k3].mean())
    isp_end = float(dimg[-k3:].mean())

    if fit is not None:
        v0 = np.asarray(fit["v0"], dtype=np.float64)
        fvals = [
            1.0, fit["speed_ms"], fit["p0"][2],
            float(v0[2]) / max(float(np.linalg.norm(v0)), 1e-9),
            fit["k_m"], fit["residual_px"],
        ]
    else:
        fvals = [0.0, np.nan, np.nan, np.nan, np.nan, np.nan]

    x = np.array([
        n, t[-1] - t[0], v_h, v_start, v_mid, v_end,
        v_end / max(v_start, 1e-6), slope, turn, straight,
        court[0, 0], court[0, 1], cam[2], d0, elev, cos_vt,
        isp_start / max(v_start, 1e-6), isp_end / max(v_end, 1e-6),
        isp_end / max(isp_start, 1e-6),
        *fvals,
    ])
    return x, v_h


class SpeedLifter:
    def __init__(self, path: Path = MODEL_PATH):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(path))

    @staticmethod
    def available(path: Path = MODEL_PATH) -> bool:
        return path.exists()

    def predict_speed(
        self,
        img_pts: np.ndarray,
        frame_offsets: list,
        fps: float,
        mapper,
        pose: tuple,
        fit: dict | None = None,
        *, time_offsets_s=None,
    ) -> float | None:
        """Lifted launch speed (m/s) for an unanchored shot, or None."""
        if len(img_pts) < MIN_OBS:
            return None
        out = lift_features(img_pts, frame_offsets, fps, mapper, pose, fit,
                            time_offsets_s=time_offsets_s)
        if out is None:
            return None
        x, v_h = out
        ratio = float(np.exp(self.booster.predict(x[None])[0]))
        return float(np.clip(v_h * ratio, SPEED_LO, SPEED_HI))
