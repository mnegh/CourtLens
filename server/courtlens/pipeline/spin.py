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
short flights (under ~0.27 s) or poor fits are labeled unknown.
"""

import json
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.db import clip_events, session
from courtlens.db.models import Calibration, Shot
from courtlens.pipeline.track_clock import track_timestamps

G = 9.81
K_DRAG = 0.018  # 0.5*rho*Cd*A/m for a padel/tennis ball, 1/m
SPIN_THRESHOLD = 0.005  # |k_m| below this is "flat"
MIN_FIT_FRAMES = 8  # at REF_FPS: rejects flight arcs under ~0.27 s
MAX_RESIDUAL_PX = 6.0  # mean reprojection error above this -> unknown
# Require both eight genuine observations and at least 8/30 seconds of flight;
# a count alone admits much shorter arcs at high frame rates.
REF_FPS = 30.0
BALL_R = 0.033  # m
# Hard-anchor weight, px of residual per meter of 3D anchor miss. The
# bounce homography point is parallax-free (ball ON the ground plane), so
# anchoring the arc there collapses the monocular depth/speed ambiguity
# the soft z-prior only dampens; the weight budgets ~15 cm of slop
# (+-1-frame bounce timing) at the scale of pixel noise.
W_ANCHOR = 40.0
# Soft launch-point horizontal prior weight (px per meter of horizontal miss
# between back-projected ball at hit_frame and the hitter's feet_court). Allows
# ~0.5-0.8 m of arm/racket reach while pinning monocular ray depth and launch
# height z0 (synthetic calibrated benchmark: unanchored median speed error
# 25.2% -> 6.6%, spin acc 0.538 -> 0.750, floor-anchored rejects 33.5% -> 25.4%).
W_LAUNCH = 5.0
LAUNCH_GATE_BASE_M = 1.8
LAUNCH_GATE_SPEED_MS = 25.0


def flight_observations(track, hit_frame, next_frame):
    """Genuine outgoing observations from one identity, before the next contact.

    A launch hidden for up to 0.12 seconds may start a new segment. Camera cuts
    end support even during that gap. The returned anchor frame is usable only
    when genuinely observed in that same segment. Missing observation metadata
    requires rebuilding tracking, rather than fitting interpolated evidence.
    """
    from courtlens.pipeline.trajectory import observation_spans

    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    fps = float(track['fps'])
    if (accepted is None or len(accepted) != len(points) or 'segments' not in track
            or not np.isfinite(fps) or fps <= 0):
        return [], None
    times = track_timestamps(track, len(points))
    if not 0 <= hit_frame < len(times):
        return [], None
    # Keep the CFR window's nominal duration, including its rounded final
    # sample, but do not let a delayed frame extend that elapsed duration.
    duration = int(np.ceil(40/REF_FPS*fps))/fps
    end = int(np.searchsorted(times, times[hit_frame]+duration+1e-8, side='right'))-1
    if next_frame is not None:
        end = min(end, next_frame-1)
    cuts = [f for f in track.get('break_frames', []) if f > hit_frame]
    if cuts:
        end = min(end, min(cuts)-1)
    spans = observation_spans(track, len(points))
    for first, last in spans:
        if last <= hit_frame:
            continue
        if first > end or times[first]-times[hit_frame] > .12+1e-8:
            break
        frames = [f for f in range(max(first, hit_frame+1), min(last, end)+1)
                  if accepted[f] and points[f] is not None and np.isfinite(points[f]).all()]
        # Never jump over an established outgoing segment to find a longer arc.
        if not frames or times[frames[0]]-times[hit_frame] > .12+1e-8:
            return [], None
        anchor = (next_frame if next_frame is not None and first <= next_frame <= last
                  and next_frame < len(points) and times[next_frame]-times[hit_frame] <= 40/REF_FPS+1e-8
                  and not any(hit_frame < cut <= next_frame for cut in cuts)
                  and accepted[next_frame] and points[next_frame] is not None
                  and np.isfinite(points[next_frame]).all() else None)
        return frames, anchor
    return [], None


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


def init_p0_from_launch(
    uv0: np.ndarray,
    launch_xy: tuple[float, float] | list[float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray | None:
    """Initial 3D position along the camera ray through `uv0` closest horizontally to `launch_xy`."""
    k = np.asarray(camera_matrix, dtype=np.float64)
    dist = np.asarray(dist_coeffs, dtype=np.float64) if dist_coeffs is not None else None
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = -r.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    uvn = np.asarray(uv0, dtype=np.float64).reshape(1, 1, 2)
    if dist is not None:
        uvn = cv2.undistortPoints(uvn, k, dist, P=k)
    u, v = uvn.reshape(2)
    d = r.T @ (np.linalg.inv(k) @ np.array([u, v, 1.0]))
    dh = d[:2]
    denom = float(np.dot(dh, dh))
    if denom < 1e-9:
        return None
    s = float(np.dot(np.asarray(launch_xy, dtype=np.float64) - cam[:2], dh) / denom)
    if s <= 0.5:
        return None
    p = cam + s * d
    p[2] = float(np.clip(p[2], 0.2, 3.2))
    return p


def launch_consistent_with_ray(
    uv0: np.ndarray,
    launch_xy: tuple[float, float] | list[float],
    dt_hit: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> bool:
    """Check that `launch_xy` lies plausibly near the 3D ray through `uv0` (rejects misattributed players)."""
    k = np.asarray(camera_matrix, dtype=np.float64)
    dist = np.asarray(dist_coeffs, dtype=np.float64) if dist_coeffs is not None else None
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = -r.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    uvn = np.asarray(uv0, dtype=np.float64).reshape(1, 1, 2)
    if dist is not None:
        uvn = cv2.undistortPoints(uvn, k, dist, P=k)
    u, v = uvn.reshape(2)
    d = r.T @ (np.linalg.inv(k) @ np.array([u, v, 1.0]))
    if abs(d[2]) < 1e-6:
        return False
    zs = np.linspace(0.1, 3.2, 32)
    ss = (zs - cam[2]) / d[2]
    ok = ss > 0.5
    if not ok.any():
        return False
    pts = cam[None, :] + ss[ok, None] * d[None, :]
    dmin = float(np.min(np.linalg.norm(pts[:, :2] - np.asarray(launch_xy, dtype=np.float64)[None, :], axis=1)))
    return dmin <= LAUNCH_GATE_BASE_M + LAUNCH_GATE_SPEED_MS * max(0.0, float(dt_hit))


def fit_shot(
    img_pts: np.ndarray,
    fps: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
    p0_guess: np.ndarray,
    v0_guess: np.ndarray,
    frame_offsets: list | None = None,
    anchor: dict | None = None,
    time_offsets_s: list | None = None,
    launch: dict | None = None,
) -> dict | None:
    """Fit 3D trajectory to Nx2 image points. Returns fit dict or None.

    frame_offsets: frame index of each observation relative to the first
    (defaults to consecutive) — keeps the physics timeline honest across
    tracking dropouts. time_offsets_s, when supplied, replaces frame_offsets
    with actual seconds relative to the first observation. Physics positions
    are interpolated on the integration grid; observations are never filled.
    anchor: optional hard 3D constraint at time t
    seconds after the first observation:
      {"kind": "floor", "xy": (x, y), "t": ...}   ball at (x, y, BALL_R)
      {"kind": "wall", "normal": .., "origin": .., "t": ...}  ball on plane
    """
    n = len(img_pts)
    if not np.isfinite(fps) or fps <= 0 or n < 2:
        return None
    dt = 1.0 / fps
    if time_offsets_s is not None:
        times = np.asarray(time_offsets_s, dtype=float)
        if (times.shape != (n,) or not np.isfinite(times).all()
                or times[0] != 0 or np.any(np.diff(times) <= 0)):
            return None
        positions = times/dt
        nearest = np.rint(positions)
        positions = np.where(np.abs(positions-nearest) < 1e-8, nearest, positions)
        offs = np.floor(positions).astype(int)
        fractions = positions-offs
        n_sim = int(np.ceil(positions[-1]))+1
    else:
        offs = np.array(frame_offsets if frame_offsets is not None else range(n), dtype=int)
        if offs.shape != (n,) or offs[0] != 0 or np.any(np.diff(offs) <= 0):
            return None
        fractions = np.zeros(n)
        n_sim = int(offs.max())+1
    a_frac = a_i0 = 0
    if anchor is not None:
        ta = anchor["t"] / dt
        a_i0 = int(np.floor(ta))
        a_frac = ta - a_i0
        n_sim = max(n_sim, a_i0 + 4)  # slack so the floor crossing exists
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
        pts3 = _simulate(p0, v0, k_m, n_sim, dt)
        sampled = ((1-fractions[:, None])*pts3[offs]
                   + fractions[:, None]*pts3[np.minimum(offs+1, n_sim-1)])
        proj, _ = cv2.projectPoints(sampled, rv, tv, k, dist)
        r = (proj.reshape(-1, 2) - img_pts).ravel()
        # Soft prior: contact height near racket height. When a hitter-depth
        # launch anchor is available, relax the fixed z=1m pull so high smashes
        # (~2.5 m) and low scoops (~0.4 m) settle at their true ray height.
        z_w = 1.5 if launch is not None else 3.0
        z_prior = z_w * (p0[2] - 1.0) / 0.7
        r = np.append(r, z_prior)
        if launch is not None:
            p_hit_xy = p0[:2] - v0[:2] * float(launch.get("dt_hit", 0.0))
            r = np.append(r, W_LAUNCH * (p_hit_xy - np.asarray(launch["xy"], dtype=np.float64)))
        if anchor is not None:
            # Anchoring at the event's time index beat a timing-free
            # "ground-touch point" variant in the harness: the measured
            # bounce position comes from the pixel AT that (possibly +-1)
            # frame, so its position and timing errors are correlated in
            # exactly the way the fixed-time form absorbs — and it rescues
            # twice as many otherwise bound-pinned fits (8% vs 15% rejects).
            pa = (1 - a_frac) * pts3[a_i0] + a_frac * pts3[a_i0 + 1]
            if anchor["kind"] == "floor":
                ax, ay = anchor["xy"]
                miss = pa - np.array([ax, ay, BALL_R])
                r = np.append(r, W_ANCHOR * miss)
            else:  # wall: ball on the glass plane (1D constraint)
                nrm = np.asarray(anchor["normal"], dtype=np.float64)
                org = np.asarray(anchor["origin"], dtype=np.float64)
                r = np.append(r, W_ANCHOR * float(nrm @ (pa - org)))
        return r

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
    # reprojection error over the pixel terms only (prior/anchor excluded)
    err = float(np.sqrt(np.mean(res.fun[: 2 * n].reshape(-1, 2) ** 2)))
    p0, v0, k_m = res.x[:3], res.x[3:6], float(res.x[6])
    return {
        "residual_px": err,
        "k_m": k_m,
        "speed_ms": float(np.linalg.norm(v0)),
        "p0": p0.tolist(),
        "v0": v0.tolist(),
        "n": int(np.ceil(positions[-1]))+1 if time_offsets_s is not None else int(offs.max())+1,
        "dt": dt,
    }


def _wall_plane(uv, camera_matrix, dist_coeffs, rvec, tvec, spec):
    """(normal, origin) of the wall quad the image ray hits, or None.

    Mirrors events.ray_hits_wall: a ball in contact with the glass lies ON
    a known 3D plane, so that plane is a hard anchor for the flight fit.
    """
    k = np.asarray(camera_matrix, dtype=np.float64)
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = -r.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    uvn = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
    if dist_coeffs is not None:
        uvn = cv2.undistortPoints(
            uvn, k, np.asarray(dist_coeffs, dtype=np.float64), P=k
        )
    u, v = uvn.reshape(2)
    d = r.T @ (np.linalg.inv(k) @ np.array([u, v, 1.0]))
    for w in spec.wall_planes:
        n = np.array(w.normal, dtype=np.float64)
        o = np.array(w.origin, dtype=np.float64)
        denom = n @ d
        if abs(denom) < 1e-9:
            continue
        t = (n @ (o - cam)) / denom
        if t <= 0:
            continue
        p = cam + t * d
        along = p[0] if abs(n[0]) < 0.5 else p[1]
        span = spec.width if abs(n[0]) < 0.5 else spec.length
        if -0.5 <= along <= span + 0.5 and -0.5 <= p[2] <= w.height + 0.5:
            return n, o
    return None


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


def lifter_applies(anchor: dict | None, fit_accepted: bool, launch: dict | None = None) -> bool:
    """Should the learned lifter supply this shot's 3D speed?

    Unanchored shots (neither landing anchor nor hitter launch anchor): always —
    the free fit rides the monocular depth/speed ambiguity and the lifter roughly
    halves its error.

    Anchored shots (floor/wall landing anchor OR hitter-depth launch anchor):
    only when the physics fit was REJECTED. An accepted anchored physics fit
    achieves ~6-8% median error vs the lifter's ~14%.
    """
    return (anchor is None and launch is None) or not fit_accepted


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    points, fps = track.get("points_raw") or track["points"], track["fps"]
    times = track_timestamps(track, len(points))

    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        events = list(
            s.exec(
                clip_events(clip_id)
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
    from courtlens.pipeline.service_speed import update_service_speeds
    managed_services = update_service_speeds(cdir, track, events, shots,
        json.loads(cal.result_json) if cal else None, cal.sport if cal else None)
    if pose is None:
        if managed_services:
            with session() as s:
                for shot in shots:
                    if shot.hit_frame in managed_services:
                        s.merge(shot)
                s.commit()
        print(f"[infer_spin] {clip_id}: no camera pose, skipping")
        on_progress(1.0)
        return {}

    # Learned lifter for shots with no flight-terminating anchor event:
    # the unanchored fit rides the monocular depth/speed ambiguity
    # (harness: median |err| ~28%, 15% rejected at the velocity bounds);
    # the lifter regresses speed from parallax-decay + camera-geometry
    # cues and roughly halves that error, including on rejected fits.
    from courtlens.models_ml.speed_lift import SpeedLifter

    lifter = SpeedLifter() if SpeedLifter.available() else None

    pframes: dict = {}
    pstride = 3
    players_file = cdir / "players.json"
    if players_file.exists():
        pdata = json.loads(players_file.read_text())
        pframes = {int(k): v for k, v in pdata.get("frames", {}).items()}
        pstride = int(pdata.get("stride", 3))
    net_y = spec.length / 2.0 if spec is not None else 10.0
    from courtlens.pipeline.rallies import hitter_feet

    event_frames = sorted(ev.frame for ev in events)
    by_frame = {ev.frame: ev for ev in events}
    updated = 0
    for i, shot in enumerate(shots):
        if shot.hit_frame in managed_services:
            continue
        # Rejected recomputations must clear every result from an older fit.
        shot.spin = 'unknown'
        shot.spin_confidence = 0.0
        shot.speed_kmh_3d = None
        shot.net_clearance_m = None
        nxt = min(
            (f for f in event_frames if f > shot.hit_frame),
            default=None,
        )
        frames, anchor_frame = flight_observations(track, shot.hit_frame, nxt)
        if len(frames) < MIN_FIT_FRAMES or times[frames[-1]]-times[frames[0]] < MIN_FIT_FRAMES/REF_FPS-1e-8:
            continue
        img = np.array([points[f] for f in frames], dtype=np.float64)

        # the flight-terminating event is a hard 3D anchor: a floor bounce
        # sits ON the ground plane (its homography position is
        # parallax-free), a wall bounce ON a known glass plane — either
        # collapses the monocular depth/speed ambiguity (see harness
        # numbers in scripts/eval_ball_speed.py)
        anchor = None
        ev = by_frame.get(anchor_frame)
        if ev is not None and spec is not None:
            t_a = (times[ev.frame]-times[frames[0]] if 'timestamps_s' in track
                   else (ev.frame-frames[0])/fps)
            if ev.type == "floor_bounce":
                floor_xy = mapper.to_court(np.array([points[ev.frame]]))[0]
                anchor = {"kind": "floor", "xy": tuple(floor_xy),
                          "t": t_a}
            elif ev.type == "wall_bounce" and ev.frame < len(points) \
                    and points[ev.frame] is not None:
                plane = _wall_plane(points[ev.frame], *pose, spec=spec)
                if plane is not None:
                    anchor = {"kind": "wall", "normal": plane[0].tolist(),
                              "origin": plane[1].tolist(), "t": t_a}

        # Soft hitter-depth launch anchor from players.json when geometrically
        # consistent with the first observation ray (pins monocular depth & z0).
        launch = None
        if pframes:
            feet = hitter_feet(
                shot.hit_frame, shot.player_id, shot.player, pframes, pstride,
                points, net_y,
            )
            dt_hit = float(times[frames[0]] - times[shot.hit_frame]) if 'timestamps_s' in track else (frames[0] - shot.hit_frame) / fps
            if feet is not None and launch_consistent_with_ray(img[0], feet, dt_hit, *pose):
                launch = {"xy": (float(feet[0]), float(feet[1])), "dt_hit": max(0.0, dt_hit)}

        # initial guesses: hitter ray-depth p0 (fallback ground z~1m) and
        # multi-frame linear homography velocity (reduces 50/60fps 2-frame noise)
        m_init = min(len(img), max(3, int(round(5 * fps / REF_FPS))))
        ground = mapper.to_court(img[:m_init])
        p0g = init_p0_from_launch(img[0], launch["xy"], *pose) if launch is not None else None
        if p0g is None:
            p0g = np.array([ground[0, 0], ground[0, 1], 1.0])
        t_init = (times[frames[:m_init]] - times[frames[0]] if 'timestamps_s' in track
                  else np.array([f - frames[0] for f in frames[:m_init]], dtype=np.float64) / fps)
        if len(t_init) >= 2 and t_init[-1] > 1e-6:
            sol, *_ = np.linalg.lstsq(np.vstack([t_init, np.ones_like(t_init)]).T, ground, rcond=None)
            velocity_guess = sol[0]
        else:
            velocity_guess = np.zeros(2)
        v0g = np.array([velocity_guess[0], velocity_guess[1], 1.0])
        offsets = [f - frames[0] for f in frames]
        clock_options = ({'time_offsets_s': (times[frames]-times[frames[0]]).tolist()}
                         if 'timestamps_s' in track else {})
        launch_options = {'launch': launch} if launch is not None else {}
        fit = fit_shot(
            img, fps, *pose, p0_guess=p0g, v0_guess=v0g,
            frame_offsets=offsets,
            anchor=anchor,
            **clock_options,
            **launch_options,
        )
        accepted = False
        if fit is None:
            shot.spin = "unknown"
            shot.spin_confidence = 0.0
        else:
            shot.spin, shot.spin_confidence = classify(
                fit["k_m"], fit["residual_px"]
            )
            if fit["residual_px"] <= MAX_RESIDUAL_PX:
                shot.speed_kmh_3d = round(fit["speed_ms"] * 3.6, 1)
                accepted = True
                if spec is not None:
                    shot.net_clearance_m = net_clearance(fit, spec)
            updated += 1
        if lifter is not None and lifter_applies(anchor, accepted, launch=launch):
            lifted = lifter.predict_speed(
                img, offsets, fps, mapper, pose, fit if accepted else None, **clock_options
            )
            if lifted is not None:
                shot.speed_kmh_3d = round(lifted * 3.6, 1)
        on_progress(0.1 + 0.9 * (i + 1) / max(len(shots), 1))

    with session() as s:
        for shot in shots:
            s.merge(shot)
        s.commit()
    on_progress(1.0)
    print(f"[infer_spin] {clip_id}: fitted {updated}/{len(shots)} shots")
    return {}
