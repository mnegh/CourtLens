"""infer_spin stage: per-shot spin class + height-corrected speed via a 3D
physics fit.

With full camera pose available, each shot's flight (hit -> next event) is fit
as a 3D projectile under gravity + quadratic drag + a signed Magnus term,
whose projection must match the observed image track. Free parameters:
initial position (3), initial velocity (3), Magnus coefficient k_m (1).

Spin classes from the fitted k_m (spin axis assumed horizontal, perpendicular
to travel — pure top/backspin model):
  k_m < -T: topspin (extra dip)   |   k_m > +T: backspin/slice (lift)
  |k_m| <= T: flat
The fitted |v0| gives speed free of ground-plane parallax — stored as
speed_kmh_3d alongside the homography estimate for comparison.

Honest limits: class-level only, never RPM; sidespin folds into "flat";
short flights (<8 frames) or poor fits are labeled unknown.
"""

import json
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.db import session
from courtlens.db.models import Calibration, Event, Shot

G = 9.81
K_DRAG = 0.018  # 0.5*rho*Cd*A/m for a padel/tennis ball, 1/m
SPIN_THRESHOLD = 0.005  # |k_m| below this is "flat"
MIN_FIT_FRAMES = 8
MAX_RESIDUAL_PX = 6.0  # mean reprojection error above this -> unknown


def _simulate(p0: np.ndarray, v0: np.ndarray, k_m: float, n: int, dt: float) -> np.ndarray:
    """Integrate n positions (including t=0) with semi-implicit Euler."""
    pts = np.empty((n, 3))
    p, v = p0.astype(np.float64).copy(), v0.astype(np.float64).copy()
    for i in range(n):
        pts[i] = p
        speed = np.linalg.norm(v)
        if speed > 1e-6:
            drag = -K_DRAG * speed * v
            # Magnus: rotate v by 90deg in its vertical travel plane
            h = np.array([v[0], v[1], 0.0])
            hn = np.linalg.norm(h)
            if hn > 1e-6:
                up_perp = np.array([-v[2] * h[0] / hn, -v[2] * h[1] / hn, hn])
                magnus = k_m * speed * up_perp
            else:
                magnus = np.zeros(3)
        else:
            drag = magnus = np.zeros(3)
        a = np.array([0.0, 0.0, -G]) + drag + magnus
        v = v + a * dt
        p = p + v * dt
    return pts


def fit_shot(
    img_pts: np.ndarray,
    fps: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
    p0_guess: np.ndarray,
    v0_guess: np.ndarray,
) -> dict | None:
    """Fit 3D trajectory to Nx2 image points. Returns fit dict or None."""
    n = len(img_pts)
    dt = 1.0 / fps
    k = np.asarray(camera_matrix, dtype=np.float64)
    dist = (
        np.asarray(dist_coeffs, dtype=np.float64)
        if dist_coeffs is not None
        else None
    )
    rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tv = np.asarray(tvec, dtype=np.float64).reshape(3, 1)

    def residuals(x):
        p0, v0, k_m = x[:3], x[3:6], x[6]
        pts3 = _simulate(p0, v0, k_m, n, dt)
        proj, _ = cv2.projectPoints(pts3, rv, tv, k, dist)
        r = (proj.reshape(-1, 2) - img_pts).ravel()
        # Soft prior: contact height near racket height. Depth along the view
        # ray trades off against speed almost freely under pixel noise
        # (monocular scale drift); this anchor pins the family down.
        z_prior = 3.0 * (p0[2] - 1.0) / 0.7
        return np.append(r, z_prior)

    # Bounds break the monocular depth/scale drift: the ball must start on
    # the court at racket-plausible height and fly at padel-plausible speeds.
    lo = np.array([-2.0, -2.0, 0.0, -45.0, -45.0, -30.0, -0.05])
    hi = np.array([12.0, 22.0, 5.0, 45.0, 45.0, 30.0, 0.05])
    x0 = np.clip(np.concatenate([p0_guess, v0_guess, [0.0]]), lo + 1e-6, hi - 1e-6)
    try:
        res = least_squares(
            residuals, x0, method="trf", bounds=(lo, hi), max_nfev=400,
        )
    except Exception:
        return None
    if not res.success and res.status <= 0:
        return None
    # A fitted velocity pinned at the box bounds is the optimizer escaping
    # along the monocular depth/scale ambiguity, not a measurement — the
    # repeated ~170 km/h "shots" in amateur rallies were exactly this.
    margin = 0.02 * (hi[3:6] - lo[3:6])
    if np.any(res.x[3:6] <= lo[3:6] + margin) or np.any(
        res.x[3:6] >= hi[3:6] - margin
    ):
        return None
    err = float(np.sqrt(np.mean(res.fun[:-1].reshape(-1, 2) ** 2)))  # drop prior term
    p0, v0, k_m = res.x[:3], res.x[3:6], float(res.x[6])
    return {
        "residual_px": err,
        "k_m": k_m,
        "speed_ms": float(np.linalg.norm(v0)),
        "p0": p0.tolist(),
        "v0": v0.tolist(),
        "n": n,
        "dt": dt,
    }


def net_clearance(fit: dict, spec) -> float | None:
    """Height margin over the sagged net tape where the fitted 3D trajectory
    crosses the net plane; None when the flight never crosses it."""
    pts = _simulate(
        np.array(fit["p0"]), np.array(fit["v0"]), fit["k_m"], fit["n"], fit["dt"]
    )
    net_y = spec.length / 2
    for i in range(len(pts) - 1):
        y0, y1 = pts[i, 1], pts[i + 1, 1]
        if (y0 - net_y) * (y1 - net_y) <= 0 and y0 != y1:
            t = (net_y - y0) / (y1 - y0)
            x = pts[i, 0] + t * (pts[i + 1, 0] - pts[i, 0])
            z = pts[i, 2] + t * (pts[i + 1, 2] - pts[i, 2])
            return round(float(z - spec.net_height_at(x)), 3)
    return None


def classify(k_m: float, residual_px: float) -> tuple[str, float]:
    if residual_px > MAX_RESIDUAL_PX:
        return "unknown", 0.0
    quality = max(0.0, 1.0 - residual_px / MAX_RESIDUAL_PX)
    strength = min(1.0, abs(k_m) / (3 * SPIN_THRESHOLD))
    if abs(k_m) <= SPIN_THRESHOLD:
        return "flat", round(quality * (1.0 - strength), 3)
    spin = "topspin" if k_m < 0 else "backspin"
    return spin, round(quality * strength, 3)


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    points, fps = track["points"], track["fps"]

    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        events = list(
            s.exec(
                select(Event).where(Event.clip_id == clip_id).order_by(Event.frame)
            )
        )
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))

    pose = None
    mapper = None
    spec = None
    if cal:
        from courtlens.court.spec import get_spec

        spec = get_spec(cal.sport)
        res = json.loads(cal.result_json)
        mapper = CourtMapper(res)
        if res.get("camera_matrix"):
            pose = (
                np.array(res["camera_matrix"]),
                np.array(res.get("dist_coeffs") or [0, 0, 0, 0, 0]),
                np.array(res["rvec"]),
                np.array(res["tvec"]),
            )
    if pose is None:
        print(f"[infer_spin] {clip_id}: no camera pose, skipping")
        on_progress(1.0)
        return {}

    event_frames = sorted(ev.frame for ev in events)
    updated = 0
    for i, shot in enumerate(shots):
        # flight window: from just after the hit to the next event (or +40)
        nxt = min(
            (f for f in event_frames if f > shot.hit_frame + 2),
            default=shot.hit_frame + 40,
        )
        frames = [
            f for f in range(shot.hit_frame + 1, min(nxt + 1, len(points)))
            if points[f] is not None
        ]
        if len(frames) < MIN_FIT_FRAMES:
            shot.spin = "unknown"
            shot.spin_confidence = 0.0
            continue
        img = np.array([points[f] for f in frames], dtype=np.float64)

        # initial guesses: apparent ground position (z~1m), homography velocity
        ground = mapper.to_court(img[:2])
        p0g = np.array([ground[0, 0], ground[0, 1], 1.0])
        v0g = np.array(
            [
                (ground[1, 0] - ground[0, 0]) * fps,
                (ground[1, 1] - ground[0, 1]) * fps,
                1.0,
            ]
        )
        fit = fit_shot(img, fps, *pose, p0_guess=p0g, v0_guess=v0g)
        if fit is None:
            shot.spin = "unknown"
            shot.spin_confidence = 0.0
        else:
            shot.spin, shot.spin_confidence = classify(
                fit["k_m"], fit["residual_px"]
            )
            if fit["residual_px"] <= MAX_RESIDUAL_PX:
                shot.speed_kmh_3d = round(fit["speed_ms"] * 3.6, 1)
                if spec is not None:
                    shot.net_clearance_m = net_clearance(fit, spec)
            updated += 1
        on_progress(0.1 + 0.9 * (i + 1) / max(len(shots), 1))

    with session() as s:
        for shot in shots:
            s.merge(shot)
        s.commit()
    on_progress(1.0)
    print(f"[infer_spin] {clip_id}: fitted {updated}/{len(shots)} shots")
    return {}
