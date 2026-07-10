"""build_track stage: raw per-frame detections -> smoothed ball track.

Pipeline: greedy gated association (rejects reflections/false positives that
jump away from the trajectory) -> linear interpolation of short gaps ->
constant-velocity Kalman filter + RTS smoother per segment.

Padel note: direction reversals (wall bounces) are real ball motion. The gate
is on *distance from the constant-velocity prediction*, which a reversal can
exceed — so a new segment starts after MISS_LIMIT consistent detections rather
than discarding them. Process noise is kept high enough that genuine bounce
kinks survive smoothing; P3 will split segments exactly at events.

Artifact: <clip_dir>/track.json
  {"points": [[x,y]|null per frame], "segments": [[start,end],...],
   "accepted": [bool per frame]}
"""

import json
from typing import Callable

import numpy as np

from courtlens.config import clip_dir

PLAY_MASK_MARGIN_FRAC = 0.04  # hull expansion as a fraction of image width

BASE_GATE_PX = 60.0  # acceptance radius at 1-frame gap (1080p-ish scale)
GATE_PER_FRAME = 40.0  # gate growth per missed frame
MAX_GAP = 5  # frames: longer gaps end a segment
MIN_SEGMENT = 4  # segments shorter than this are dropped as noise

STATIC_RUN_FRAMES = 8  # consecutive near-motionless detections = distractor
STATIC_RUN_PX = 2.5  # per-frame displacement below this counts as motionless


def suppress_static_runs(detections: list) -> tuple[list, int]:
    """Drop runs of >=STATIC_RUN_FRAMES near-motionless detections.

    The fine-tuned detector falls back to spare balls lying near the net
    when the in-play ball is truly invisible (far-court amateur padel).
    An in-play ball never hovers within ~2px for 8+ frames — even a lob
    apex keeps horizontal motion — so these runs are distractors, not
    track candidates. Balls at rest between rallies are also dropped,
    which is correct: they are not in play.
    """
    out = list(detections)
    dropped = 0
    i = 0
    n = len(out)
    while i < n:
        if out[i] is None:
            i += 1
            continue
        j = i
        while (j + 1 < n and out[j + 1] is not None
               and np.hypot(out[j + 1][0] - out[j][0],
                            out[j + 1][1] - out[j][1]) < STATIC_RUN_PX):
            j += 1
        if j - i + 1 >= STATIC_RUN_FRAMES:
            for k in range(i, j + 1):
                out[k] = None
                dropped += 1
        i = j + 1
    return out, dropped
NEW_SEG_CONSISTENT = 3  # consecutive mutually-consistent rejects start a new segment


def _associate(dets: list, width: int) -> tuple[list, list]:
    """Greedy gating. Returns (accepted point or None per frame, segments)."""
    scale = width / 1920.0  # gates were tuned for 1080p-width footage
    base_gate, gate_pf = BASE_GATE_PX * scale, GATE_PER_FRAME * scale

    n = len(dets)
    out: list = [None] * n
    segments: list[list[int]] = []
    seg_start = None
    last_f = None
    last_p = None
    vel = np.zeros(2)
    pending: list[tuple[int, np.ndarray]] = []  # rejected-but-consistent run

    def close_segment(end_f: int) -> None:
        nonlocal seg_start
        if seg_start is not None and end_f - seg_start + 1 >= MIN_SEGMENT:
            segments.append([seg_start, end_f])
        elif seg_start is not None:
            for f in range(seg_start, end_f + 1):
                out[f] = None
        seg_start = None

    for f in range(n):
        d = dets[f]
        if d is None:
            if last_f is not None and f - last_f > MAX_GAP:
                close_segment(last_f)
                last_f = last_p = None
                vel = np.zeros(2)
            continue
        p = np.array(d[:2])

        if last_p is None:
            seg_start = f
            out[f] = p
            last_f, last_p = f, p
            vel = np.zeros(2)
            pending = []
            continue

        gap = f - last_f
        if gap > MAX_GAP:
            close_segment(last_f)
            seg_start = f
            out[f] = p
            last_f, last_p = f, p
            vel = np.zeros(2)
            pending = []
            continue

        predicted = last_p + vel * gap
        gate = base_gate + gate_pf * (gap - 1)
        if np.linalg.norm(p - predicted) <= gate:
            out[f] = p
            new_vel = (p - last_p) / gap
            vel = 0.5 * vel + 0.5 * new_vel if np.any(vel) else new_vel
            last_f, last_p = f, p
            pending = []
        else:
            # Rejected. A consistent run of rejects = the track jumped
            # (new rally, tracker was on a reflection): restart there.
            if pending and (
                f - pending[-1][0] <= 2
                and np.linalg.norm(p - pending[-1][1]) <= base_gate * 2
            ):
                pending.append((f, p))
            else:
                pending = [(f, p)]
            if len(pending) >= NEW_SEG_CONSISTENT:
                close_segment(last_f)
                seg_start = pending[0][0]
                for pf, pp in pending:
                    out[pf] = pp
                (last_f, last_p) = (pending[-1][0], pending[-1][1])
                vel = (pending[-1][1] - pending[0][1]) / max(
                    pending[-1][0] - pending[0][0], 1
                )
                pending = []
    if last_f is not None:
        close_segment(last_f)
    return out, segments


def _interpolate(points: list, segments: list) -> None:
    """Fill interior gaps (≤ MAX_GAP by construction) linearly, in place."""
    for s, e in segments:
        last = None
        for f in range(s, e + 1):
            if points[f] is not None:
                if last is not None and f - last > 1:
                    a, b = points[last], points[f]
                    for g in range(last + 1, f):
                        t = (g - last) / (f - last)
                        points[g] = a + (b - a) * t
                last = f


def _rts_smooth(points: list, segments: list, fps: float) -> None:
    """Constant-velocity Kalman + RTS smoother per segment, in place."""
    dt = 1.0 / fps
    f_mat = np.eye(4)
    f_mat[0, 2] = f_mat[1, 3] = dt
    h_mat = np.zeros((2, 4))
    h_mat[0, 0] = h_mat[1, 1] = 1.0
    # High process noise: a padel ball genuinely accelerates hard at hits and
    # bounces; smoothing must not erase those kinks.
    accel_sigma = 3000.0  # px/s^2
    q_base = np.array(
        [[dt**4 / 4, 0, dt**3 / 2, 0],
         [0, dt**4 / 4, 0, dt**3 / 2],
         [dt**3 / 2, 0, dt**2, 0],
         [0, dt**3 / 2, 0, dt**2]]
    ) * accel_sigma**2
    r_mat = np.eye(2) * 4.0**2  # ~2px detection noise

    for s, e in segments:
        idx = [f for f in range(s, e + 1) if points[f] is not None]
        if len(idx) < 3:
            continue
        zs = np.array([points[f] for f in idx])
        m = len(idx)
        xs_f = np.zeros((m, 4))
        ps_f = np.zeros((m, 4, 4))
        xs_p = np.zeros((m, 4))
        ps_p = np.zeros((m, 4, 4))

        x = np.array([zs[0, 0], zs[0, 1], 0, 0])
        p_cov = np.diag([25.0, 25.0, 1e6, 1e6])
        for i in range(m):
            if i > 0:
                steps = idx[i] - idx[i - 1]
                f_step = np.eye(4)
                f_step[0, 2] = f_step[1, 3] = dt * steps
                x = f_step @ x
                p_cov = f_step @ p_cov @ f_step.T + q_base * steps
            xs_p[i], ps_p[i] = x, p_cov
            innov = zs[i] - h_mat @ x
            s_mat = h_mat @ p_cov @ h_mat.T + r_mat
            k_gain = p_cov @ h_mat.T @ np.linalg.inv(s_mat)
            x = x + k_gain @ innov
            p_cov = (np.eye(4) - k_gain @ h_mat) @ p_cov
            xs_f[i], ps_f[i] = x, p_cov

        xs_s = xs_f.copy()
        for i in range(m - 2, -1, -1):
            steps = idx[i + 1] - idx[i]
            f_step = np.eye(4)
            f_step[0, 2] = f_step[1, 3] = dt * steps
            c = ps_f[i] @ f_step.T @ np.linalg.inv(ps_p[i + 1])
            xs_s[i] = xs_f[i] + c @ (xs_s[i + 1] - xs_p[i + 1])
        for i, f in enumerate(idx):
            points[f] = xs_s[i][:2]


def build_track(
    detections: list, width: int, fps: float
) -> tuple[list, list, list, list]:
    """Core logic, separated from file I/O for testability.

    Returns (smoothed points, segments, accepted mask, raw points) — raw =
    gated + interpolated but NOT smoothed. Event detection needs the raw
    kinks; smoothing rounds off exactly the bounce/hit signatures it looks for.
    """
    points, segments = _associate(detections, width)
    accepted = [p is not None for p in points]
    _interpolate(points, segments)
    raw = [None if p is None else np.array(p, copy=True) for p in points]
    _rts_smooth(points, segments, fps)
    return points, segments, accepted, raw


def play_area_hull(clip_id: str, width: int, height: int) -> np.ndarray | None:
    """Image-space convex hull of the calibrated court volume (floor corners +
    glass tops + air above), used to drop detections from neighboring courts.
    Returns Nx2 hull or None when the clip has no pose calibration."""
    import cv2

    from courtlens.court.spec import get_spec
    from courtlens.db import session
    from courtlens.db.models import Calibration
    from sqlmodel import select

    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    if cal is None:
        return None
    res = json.loads(cal.result_json)
    if not res.get("camera_matrix"):
        return None
    spec = get_spec(cal.sport)
    corners = []
    for x in (0.0, spec.width):
        for y in (0.0, spec.length):
            for z in (0.0, 3.0, 7.0):  # floor, glass top, lob airspace
                corners.append((x, y, z))
    proj, _ = cv2.projectPoints(
        np.array(corners, dtype=np.float64),
        np.array(res["rvec"], dtype=np.float64),
        np.array(res["tvec"], dtype=np.float64),
        np.array(res["camera_matrix"], dtype=np.float64),
        np.array(res.get("dist_coeffs") or [0, 0, 0, 0, 0], dtype=np.float64),
    )
    pts = proj.reshape(-1, 2).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    # expand outward from the centroid so near-boundary balls survive
    c = hull.mean(axis=0)
    margin = PLAY_MASK_MARGIN_FRAC * width
    out = []
    for p in hull:
        d = p - c
        n = np.linalg.norm(d)
        out.append(p + d / n * margin if n > 1e-6 else p)
    return np.array(out, dtype=np.float32)


def apply_play_mask(detections: list, hull: np.ndarray) -> tuple[list, int]:
    """None-out detections outside the hull. Returns (filtered, n_dropped)."""
    import cv2

    filtered = list(detections)
    dropped = 0
    for i, d in enumerate(filtered):
        if d is None:
            continue
        if cv2.pointPolygonTest(hull, (float(d[0]), float(d[1])), False) < 0:
            filtered[i] = None
            dropped += 1
    return filtered, dropped


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    raw = json.loads((cdir / "ball_raw.json").read_text())
    hull = play_area_hull(clip_id, raw["width"], raw["height"])
    if hull is not None:
        raw["detections"], n_dropped = apply_play_mask(raw["detections"], hull)
        print(f"[build_track] {clip_id}: play-area mask dropped {n_dropped} detections")
    raw["detections"], n_static = suppress_static_runs(raw["detections"])
    if n_static:
        print(f"[build_track] {clip_id}: static-run filter dropped {n_static} detections")
    on_progress(0.1)
    points, segments, accepted, points_raw = build_track(
        raw["detections"], raw["width"], raw["fps"]
    )

    def ser(pts: list) -> list:
        return [
            [float(p[0]), float(p[1])] if p is not None else None for p in pts
        ]

    (cdir / "track.json").write_text(
        json.dumps(
            {
                "fps": raw["fps"],
                "width": raw["width"],
                "height": raw["height"],
                "points": ser(points),
                "points_raw": ser(points_raw),
                "segments": segments,
                "accepted": accepted,
            }
        )
    )
    on_progress(1.0)
    print(f"[build_track] {clip_id}: {len(segments)} segments")
    return {}
