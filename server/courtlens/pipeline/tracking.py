"""build_track stage: raw per-frame detections -> smoothed ball track.

Pipeline: prediction-gated association over the detector's candidate blobs
(the tracked trajectory is extrapolated each frame — a steady-state Kalman
predictor — and the candidate nearest the prediction wins; faint candidates
below the standalone threshold are accepted only when they land tight on the
prediction, recovering frames where the ball is barely visible) -> gap
inpainting (vertex-aware two-segment fill when the gap hides a trajectory
corner, linear otherwise) -> constant-velocity Kalman filter + RTS smoother
per segment.

Padel note: direction reversals (wall bounces) are real ball motion. The gate
is on *distance from the constant-velocity prediction*, which a reversal can
exceed — so a new segment starts after a run of consistent detections rather
than discarding them. Process noise is kept high enough that genuine bounce
kinks survive smoothing.

Artifact: <clip_dir>/track.json
  {"points": [[x,y]|null per frame], "segments": [[start,end],...],
   "accepted": [bool per frame]}
"""

import json
from typing import Callable

import numpy as np

from courtlens.config import clip_dir


BASE_GATE_PX = 60.0  # acceptance radius at 1-frame gap (1080p-ish scale)
GATE_PER_FRAME = 40.0  # gate growth per missed frame
MAX_GAP = 5  # frames at REF_FPS: longer gaps end a segment
# Frame-count / px-per-frame constants (MAX_GAP, STATIC_RUN_*,
# VERTEX_MIN_SPEED) are durations and speeds tuned on ~30 fps footage.
# At higher fps the same frame counts span less real time and per-frame
# displacements shrink, so build_track scales them by
# fscale = max(1, round(fps/REF_FPS)): counts multiply, px/frame speeds
# divide. The association gates (BASE_GATE_PX/GATE_PER_FRAME) stay as-is:
# smaller per-frame motion just makes them relatively looser, which is
# functional (see docs/FPS_SCALING_AUDIT.md item 4).
REF_FPS = 30.0
MIN_SEGMENT = 4  # segments shorter than this are dropped as noise
NEW_SEG_CONSISTENT = 3  # consecutive mutually-consistent rejects start a new segment

SCORE_STANDALONE = 0.5  # candidates at/above this can seed or extend a track
LOW_GATE_FRAC = 0.45  # faint candidates must land this tight on the prediction
MIN_TRACK_FOR_LOW = 2  # accepted points needed before faint recovery kicks in

STATIC_RUN_FRAMES = 8  # consecutive near-motionless detections = distractor
STATIC_RUN_PX = 2.5  # per-frame displacement below this counts as motionless

# Vertex-aware gap inpainting (occlusion gaps at racket contacts): linear
# fill cuts the trajectory corner when the ball turns inside the gap, which
# poisons event kinks, speed fits and stroke ball-features. Per gap, fit
# constant-velocity lines to a few real points on each side; only when the
# directions clearly disagree AND the lines meet inside the gap AND both
# fits + the meeting point are tight does the fill become two segments
# joined at the reconstructed vertex. Anything else (smooth flight, noisy
# fits, padel wall+strike double vertices) keeps the linear fill — a
# hallucinated corner is worse than a cut one. Thresholds in px are at
# 1920-width scale, like the association gates.
VERTEX_FIT_PTS = 6  # real points per side for the velocity fit
VERTEX_MIN_PTS = 3  # fewer than this on either side -> linear
VERTEX_FIT_SPAN = 10  # side windows reach at most this many frames from the gap
VERTEX_MIN_TURN_DEG = 25.0  # smaller direction change reads as flight curvature
VERTEX_MIN_SPEED = 1.5  # px/frame: below this, direction is noise
VERTEX_MAX_RESID = 8.0  # px RMS: side fit worse than this isn't a line
VERTEX_MAX_MISS = 15.0  # px: lines that don't nearly meet -> not one vertex


def suppress_static_runs(detections: list, fscale: int = 1) -> tuple[list, list]:
    """Drop runs of >=STATIC_RUN_FRAMES near-motionless detections.

    The fine-tuned detector falls back to spare balls lying near the net
    when the in-play ball is truly invisible (far-court amateur padel).
    An in-play ball never hovers within ~2px for 8+ frames — even a lob
    apex keeps horizontal motion — so these runs are distractors, not
    track candidates. Balls at rest between rallies are also dropped,
    which is correct: they are not in play.

    Returns (filtered detections, dropped [x, y] positions) — the positions
    double as a spatial blacklist for the faint candidate blobs the same
    distractors produce on other frames.
    """
    out = list(detections)
    dropped: list[list[float]] = []
    static_px = STATIC_RUN_PX / fscale
    run_frames = STATIC_RUN_FRAMES * fscale
    i = 0
    n = len(out)
    while i < n:
        if out[i] is None:
            i += 1
            continue
        j = i
        while (j + 1 < n and out[j + 1] is not None
               and np.hypot(out[j + 1][0] - out[j][0],
                            out[j + 1][1] - out[j][1]) < static_px):
            j += 1
        if j - i + 1 >= run_frames:
            for k in range(i, j + 1):
                dropped.append([float(out[k][0]), float(out[k][1])])
                out[k] = None
        i = j + 1
    return out, dropped


def _associate(cands: list, width: int, fscale: int = 1) -> tuple[list, list]:
    """Prediction-gated association over per-frame candidate lists.

    cands: per frame, a list of (x, y, score) sorted by score desc (may be
    empty). The track state (last position + EMA velocity, i.e. a steady-state
    Kalman predictor) is extrapolated to each frame; among candidates inside
    the gate the one nearest the prediction wins. Candidates below
    SCORE_STANDALONE never seed or restart a track — they are only accepted
    within LOW_GATE_FRAC of the gate once the track is established, recovering
    frames where the ball is too faint for a standalone detection.

    Returns (accepted point or None per frame, segments).
    """
    scale = width / 1920.0  # gates were tuned for 1080p-width footage
    base_gate, gate_pf = BASE_GATE_PX * scale, GATE_PER_FRAME * scale
    max_gap = MAX_GAP * fscale

    n = len(cands)
    out: list = [None] * n
    segments: list[list[int]] = []
    seg_start = None
    seg_count = 0  # accepted points in the current segment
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

    def seed(f: int, p: np.ndarray) -> None:
        nonlocal seg_start, seg_count, last_f, last_p, vel, pending
        seg_start = f
        seg_count = 1
        out[f] = p
        last_f, last_p = f, p
        vel = np.zeros(2)
        pending = []

    for f in range(n):
        cs = cands[f]
        # top standalone-strength candidate (lists are sorted by score desc)
        high = np.array(cs[0][:2]) if cs and cs[0][2] > SCORE_STANDALONE else None

        if last_p is None:
            if high is not None:
                seed(f, high)
            continue

        gap = f - last_f
        if gap > max_gap:
            close_segment(last_f)
            if high is not None:
                seed(f, high)
            else:
                last_f = last_p = None
                vel = np.zeros(2)
            continue

        predicted = last_p + vel * gap
        gate = base_gate + gate_pf * (gap - 1)
        # A standalone-strength detection inside the gate always beats a faint
        # blob, even one closer to the prediction — the EMA prediction lags a
        # fast ball, and picking by raw distance lets ghost blobs steal the
        # track from the real (detected) ball.
        best = None  # (distance, position)
        best_faint = None
        for c in cs:
            p = np.array(c[:2])
            d = float(np.linalg.norm(p - predicted))
            if c[2] > SCORE_STANDALONE:
                if d <= gate and (best is None or d < best[0]):
                    best = (d, p)
            elif (seg_count >= MIN_TRACK_FOR_LOW
                    and d <= gate * LOW_GATE_FRAC
                    and (best_faint is None or d < best_faint[0])):
                best_faint = (d, p)
        if best is None:
            best = best_faint

        if best is not None:
            p = best[1]
            out[f] = p
            new_vel = (p - last_p) / gap
            vel = 0.5 * vel + 0.5 * new_vel if np.any(vel) else new_vel
            last_f, last_p = f, p
            seg_count += 1
            pending = []
        elif high is not None:
            # Rejected. A consistent run of rejects = the track jumped
            # (new rally, tracker was on a reflection): restart there.
            if pending and (
                f - pending[-1][0] <= 2
                and np.linalg.norm(high - pending[-1][1]) <= base_gate * 2
            ):
                pending.append((f, high))
            else:
                pending = [(f, high)]
            if len(pending) >= NEW_SEG_CONSISTENT:
                close_segment(last_f)
                seg_start = pending[0][0]
                seg_count = len(pending)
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


def _cut_static_runs(points: list, segments: list, fscale: int = 1) -> list:
    """None-out near-motionless runs in the associated track and re-split
    segments around the holes.

    The pre-association static filter only sees top-1 detections; a distractor
    that surfaces as a lower-ranked candidate can still capture the track once
    the prediction goes stationary (EMA velocity decays to zero and the static
    blob stays inside the recovery gate indefinitely). A ball in play never
    sits still for STATIC_RUN_FRAMES, so cut such runs out of the output too.
    """
    new_segments: list[list[int]] = []
    static_px = STATIC_RUN_PX / fscale
    run_frames = STATIC_RUN_FRAMES * fscale
    max_gap = MAX_GAP * fscale
    for s, e in segments:
        idx = [f for f in range(s, e + 1) if points[f] is not None]
        # mark static runs among consecutive accepted points
        i = 0
        while i < len(idx):
            j = i
            while (j + 1 < len(idx)
                   and np.hypot(points[idx[j + 1]][0] - points[idx[j]][0],
                                points[idx[j + 1]][1] - points[idx[j]][1])
                   < static_px * (idx[j + 1] - idx[j])):
                j += 1
            if j - i + 1 >= run_frames:
                for k in range(i, j + 1):
                    points[idx[k]] = None
            i = j + 1
        # re-split what survives at gaps the associator would not have bridged
        kept = [f for f in idx if points[f] is not None]
        span_start = None
        prev = None
        for f in kept + [None]:
            if f is not None and prev is not None and f - prev <= max_gap:
                prev = f
                continue
            if span_start is not None:
                if prev - span_start + 1 >= MIN_SEGMENT:
                    new_segments.append([span_start, prev])
                else:
                    for g in range(span_start, prev + 1):
                        points[g] = None
            span_start, prev = f, f
    return new_segments


def _fit_velocity(points: list, frames: list) -> tuple[np.ndarray, float]:
    """Constant-velocity least-squares fit over real points at the given
    frames. Returns (velocity px/frame, residual RMS px)."""
    t = np.array(frames, dtype=np.float64)
    p = np.array([points[f] for f in frames], dtype=np.float64)
    a_mat = np.stack([np.ones_like(t), t - t.mean()], axis=1)
    coef, *_ = np.linalg.lstsq(a_mat, p, rcond=None)
    resid = p - a_mat @ coef
    rms = float(np.sqrt((resid**2).sum(axis=1).mean()))
    return coef[1], rms


def _vertex_fill(
    points: list, idx: list, ai: int, bi: int, scale: float, fscale: int = 1
) -> dict | None:
    """Try reconstructing a trajectory corner inside the gap between real
    frames idx[ai] and idx[bi]. Returns {frame: [x, y]} fills, or None when
    the evidence doesn't support a single clean vertex (caller fills
    linearly). See the VERTEX_* constants for the gating rationale."""
    a, b = idx[ai], idx[bi]
    left = [f for f in idx[max(0, ai - VERTEX_FIT_PTS + 1): ai + 1]
            if f > a - VERTEX_FIT_SPAN]
    right = [f for f in idx[bi: bi + VERTEX_FIT_PTS] if f < b + VERTEX_FIT_SPAN]
    if len(left) < VERTEX_MIN_PTS or len(right) < VERTEX_MIN_PTS:
        return None
    vl, resid_l = _fit_velocity(points, left)
    vr, resid_r = _fit_velocity(points, right)
    if max(resid_l, resid_r) > VERTEX_MAX_RESID * scale:
        return None
    sl, sr = float(np.linalg.norm(vl)), float(np.linalg.norm(vr))
    if min(sl, sr) < VERTEX_MIN_SPEED * scale / fscale:
        return None
    if float(np.dot(vl, vr)) / (sl * sr) > np.cos(np.radians(VERTEX_MIN_TURN_DEG)):
        return None

    # Anchor each line at the actual measured endpoint (the fit contributes
    # only the direction) so the fill stays continuous with the real track,
    # then find the single time where the two lines pass closest.
    pa = np.asarray(points[a], dtype=np.float64)
    pb = np.asarray(points[b], dtype=np.float64)
    c0 = (pa - vl * a) - (pb - vr * b)
    dv = vl - vr
    d2 = float(np.dot(dv, dv))
    if d2 < 1e-9:
        return None
    t_star = -float(np.dot(c0, dv)) / d2
    if not (a + 0.05 < t_star < b - 0.05):
        # corner isn't inside the gap: at the endpoints linear is already
        # right; outside entirely means the model doesn't fit this gap
        return None
    if float(np.linalg.norm(c0 + dv * t_star)) > VERTEX_MAX_MISS * scale:
        return None

    vertex = ((pa + vl * (t_star - a)) + (pb + vr * (t_star - b))) / 2.0
    fills = {}
    for g in range(a + 1, b):
        if g <= t_star:
            t = (g - a) / (t_star - a)
            fills[g] = pa + (vertex - pa) * t
        else:
            t = (g - t_star) / (b - t_star)
            fills[g] = vertex + (pb - vertex) * t
    return fills


def _interpolate(
    points: list, segments: list, width: int | None = None, fscale: int = 1
) -> None:
    """Fill interior gaps (≤ MAX_GAP by construction) in place: two-segment
    vertex fill when the gap clearly hides a trajectory corner (see
    _vertex_fill), plain linear otherwise."""
    scale = (width / 1920.0) if width else 1.0
    for s, e in segments:
        idx = [f for f in range(s, e + 1) if points[f] is not None]
        for ai in range(len(idx) - 1):
            a, b = idx[ai], idx[ai + 1]
            if b - a <= 1:
                continue
            fills = (
                _vertex_fill(points, idx, ai, ai + 1, scale, fscale)
                if width else None
            )
            if fills is None:
                pa = np.asarray(points[a], dtype=np.float64)
                pb = np.asarray(points[b], dtype=np.float64)
                fills = {
                    g: pa + (pb - pa) * ((g - a) / (b - a))
                    for g in range(a + 1, b)
                }
            for g, p in fills.items():
                points[g] = p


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


def _normalize_candidates(detections: list) -> list:
    """Accept both artifact formats: per-frame [x, y, score] | None (legacy)
    or per-frame [[x, y, score], ...] candidate lists."""
    out = []
    for d in detections:
        if d is None or len(d) == 0:
            out.append([])
        elif isinstance(d[0], (list, tuple, np.ndarray)):
            out.append(d)
        else:
            out.append([d])
    return out


def build_track(
    detections: list, width: int, fps: float
) -> tuple[list, list, list, list]:
    """Core logic, separated from file I/O for testability.

    detections: per frame, either a single [x, y, score] / None (legacy) or a
    score-desc list of candidate blobs. Returns (smoothed points, segments,
    accepted mask, raw points) — raw = gated + interpolated but NOT smoothed.
    Event detection needs the raw kinks; smoothing rounds off exactly the
    bounce/hit signatures it looks for.
    """
    fscale = max(1, round(float(fps or REF_FPS) / REF_FPS))
    points, segments = _associate(_normalize_candidates(detections), width, fscale)
    segments = _cut_static_runs(points, segments, fscale)
    accepted = [p is not None for p in points]
    _interpolate(points, segments, width, fscale)
    raw = [None if p is None else np.array(p, copy=True) for p in points]
    _rts_smooth(points, segments, fps)
    return points, segments, accepted, raw


MASK_GRID_PX = 8  # ray-mask resolution (cells)
MASK_BOX_MARGIN_M = 1.0  # court box expanded horizontally (calibration slop)
MASK_AIR_H = 7.0  # lob airspace cap, matches the old hull's top corners


def play_area_mask(clip_id: str, width: int, height: int) -> np.ndarray | None:
    """Boolean grid (H//G x W//G): does this pixel's camera ray pass through
    the court volume at all?

    The old convex hull of projected court corners covered nearly the whole
    frame on behind-court mounts, so lounge areas beside the glass and the
    glass panels themselves (reflections of our own ball — detector-proof
    by appearance, see PROGRESS 2026-07-22) sailed through. A ray that
    never intersects the court box cannot contain the in-play ball, even
    airborne. Rays through the glass INTO the court volume (background
    courts behind our far glass) still pass — that band remains a known
    monocular limit. None when the clip has no pose calibration."""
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
    k = np.array(res["camera_matrix"], dtype=np.float64)
    dist = np.array(res.get("dist_coeffs") or [0, 0, 0, 0, 0], dtype=np.float64)
    r, _ = cv2.Rodrigues(np.array(res["rvec"], dtype=np.float64).reshape(3))
    cam = -r.T @ np.array(res["tvec"], dtype=np.float64).reshape(3)

    g = MASK_GRID_PX
    gw, gh = (width + g - 1) // g, (height + g - 1) // g
    us, vs = np.meshgrid(
        (np.arange(gw) + 0.5) * g, (np.arange(gh) + 0.5) * g
    )
    uv = np.stack([us.ravel(), vs.ravel()], axis=1).astype(np.float64)
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, dist, P=k).reshape(-1, 2)
    ones = np.ones((len(und), 1))
    dirs = (r.T @ (np.linalg.inv(k) @ np.hstack([und, ones]).T)).T

    m = MASK_BOX_MARGIN_M
    lo = np.array([-m, -m, 0.0])
    hi = np.array([spec.width + m, spec.length + m, MASK_AIR_H])
    # slab test: ray cam + t*dir vs the court box, t > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dirs
        t0 = (lo - cam) * inv
        t1 = (hi - cam) * inv
    tmin = np.nanmax(np.minimum(t0, t1), axis=1)
    tmax = np.nanmin(np.maximum(t0, t1), axis=1)
    hits = (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0)
    mask = hits.reshape(gh, gw)
    # one-cell dilation keeps boundary balls (detector jitter) alive
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return mask


def _in_mask(mask: np.ndarray, x: float, y: float) -> bool:
    gy = min(int(y) // MASK_GRID_PX, mask.shape[0] - 1)
    gx = min(int(x) // MASK_GRID_PX, mask.shape[1] - 1)
    return bool(mask[max(gy, 0), max(gx, 0)])


def apply_play_mask(detections: list, mask: np.ndarray) -> tuple[list, int]:
    """None-out detections whose ray misses the court volume."""
    filtered = list(detections)
    dropped = 0
    for i, d in enumerate(filtered):
        if d is None:
            continue
        if not _in_mask(mask, float(d[0]), float(d[1])):
            filtered[i] = None
            dropped += 1
    return filtered, dropped


def _filter_candidates(
    cands: list, mask: np.ndarray | None, blacklist: list
) -> list:
    """Drop candidates outside the play mask or near a static-distractor
    position (spare balls emit faint blobs on frames the top-1 filter never
    saw)."""
    bl = np.array(blacklist, dtype=np.float64).reshape(-1, 2)
    out = []
    for frame_cands in cands:
        kept = []
        for c in frame_cands:
            x, y = float(c[0]), float(c[1])
            if mask is not None and not _in_mask(mask, x, y):
                continue
            # 2*STATIC_RUN_PX here is a spatial radius around a known
            # distractor position, not a per-frame speed — no fps scaling
            if len(bl) and np.hypot(bl[:, 0] - x, bl[:, 1] - y).min() < 2 * STATIC_RUN_PX:
                continue
            kept.append(c)
        out.append(kept)
    return out


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    raw = json.loads((cdir / "ball_raw.json").read_text())
    mask = play_area_mask(clip_id, raw["width"], raw["height"])
    if mask is not None:
        raw["detections"], n_dropped = apply_play_mask(raw["detections"], mask)
        print(f"[build_track] {clip_id}: play-area mask dropped {n_dropped} detections")
    raw["detections"], static_pos = suppress_static_runs(
        raw["detections"], max(1, round(float(raw["fps"] or REF_FPS) / REF_FPS))
    )
    if static_pos:
        print(f"[build_track] {clip_id}: static-run filter dropped "
              f"{len(static_pos)} detections")
    cands = raw.get("candidates")
    if cands is not None:
        cands = _filter_candidates(cands, mask, static_pos)
    else:  # legacy artifact without candidate blobs
        cands = raw["detections"]
    on_progress(0.1)
    points, segments, accepted, points_raw = build_track(
        cands, raw["width"], raw["fps"]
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
