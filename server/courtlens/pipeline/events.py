"""detect_events stage: hits, floor bounces, wall bounces from the track.

Kinematic candidates come from velocity sign changes on the smoothed track.
Classification uses full camera pose where it is geometrically sound:
- wall_bounce: the kink's image ray intersects a known wall quad in 3D (the
  wall plane removes monocular depth ambiguity), gated by apparent-ground
  proximity to that wall.
- floor_bounce vs hit: genuinely ambiguous from one camera when the hit does
  not change horizontal direction (both show a falling->rising flip with a
  V-shaped apparent court path). Heuristic: horizontal direction change =>
  hit, else floor_bounce. The planned learned classifier (trained on manual
  edits) and player positions will resolve this properly.
Audio onsets (racket impacts are sharp broadband transients) only BOOST the
confidence of kinematically-detected events within a +/-3 frame window — they
never create events on their own, so noise from neighboring courts (rarely
coincident with a trajectory kink within ~50 ms) cannot inject false events.

Auto events are replaced on each run; manual events (source="manual") persist.
"""

import json
from pathlib import Path
from typing import Callable

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.db import session
from courtlens.db.models import Calibration, Event
from courtlens.pipeline.speed import compute_shots

# frames at REF_FPS, scaled by fscale like the windows below
WALL_DEDUPE_FRAMES = 3  # wall-vs-wall and wall-vs-learned readings of one kink
KINK_DEDUPE_FRAMES = 2  # events refined onto (nearly) the same vertex
REVIEW_TOL = 4  # frames: a human-reviewed moment owns this neighbourhood
V_SMOOTH = 2  # frames each side for velocity averaging
REFINE_WINDOW = 6  # frames each side searched for the true trajectory vertex
REFINE_FIT = 5  # frames each side of a candidate vertex used for line fits
REFINE_MIN_PTS = 3  # real (non-interpolated) points required per side
REFINE_GATE = 3  # only refine when a frame this close to the event is filled
REFINE_MIN_RATIO = 4.0  # single-line SSE must exceed split SSE by this to move
REFINE_MIN_ANGLE_DEG = 20.0  # fitted in/out velocities must bend at least this
MIN_VY_MS = 1.2  # m/s: minimum fall/rise speed for a floor bounce
MIN_REV_MS = 1.5  # m/s: minimum approach/depart speed for reversals
WALL_MARGIN_M = 0.9  # court-coord distance from a wall to call it a wall bounce
SPEED_JUMP_RATIO = 1.6  # |v| jump that suggests a hit even without reversal
MERGE_WINDOW = 4  # frames: candidates closer than this are merged
AUDIO_WINDOW = 3  # frames: audio onset within this of a hit boosts confidence
# Which wall-bounce readings may enter the event list (padel): "kinematic"
# (ray meets a wall plane + orientation-matched reversal, fixed conf 0.7) and
# "learned" (4-class classifier, ray-vetoed). A kink that loses its wall
# reading falls back to the learned hit/floor reading, if any.
# Default: none. On the unseen-venue benchmark
# (2026-11-27) 1 of 494 train wall readings matched a labelled wall; dropping
# them took test precision 0.103 -> 0.181 (F1 +0.10, CI 0.06-0.14). The
# learned class never fires. Unused kinks still extend rallies
# (rallies.RALLY_WALL_ACTIVITY).
WALL_SOURCES: tuple = ()
# Between-point ball handling (bouncing the ball on the racket, walking it
# back) is real racket contact and classifies as hits — but it chains
# adjacent rallies together and inflates shots. In play the same player
# NEVER hits twice in a row, and a handling touch leaves the ball local,
# while any real shot sends it flying (fdae886c: consecutive same-pid hit
# pairs travel median 118 px vs 475 px for real exchanges). Chains of
# HANDLING_MIN_HITS+ consecutive same-pid hits whose links all stay under
# HANDLING_TRAVEL_FRAC are dropped, except a final touch that launches
# the ball (a serve growing out of the handling stretch).
HANDLING_MAX_GAP_S = 2.5  # links longer than this are separated by rally logic anyway
HANDLING_TRAVEL_FRAC = 0.13  # of frame width (~250 px at 1920)
HANDLING_MIN_HITS = 2
# Inter-segment ray-intersection hit proposals: when a hard hit or
# off-frame deflection splits tracking into two consecutive segments, the
# event classifier pads both ends with None and cannot see the velocity turn.
# Fitting quadratic trajectories to each side and intersecting their boundary
# tangents recovers those contacts across both padel and tennis.
STITCH_REVERSAL_SEGMENTS = True
STITCH_MAX_GAP_S = 0.10
JUNCTION_HITS_ENABLED = True
JUNCTION_MAX_GAP_S = 0.60
JUNCTION_MIN_TURN_DEG = 25.0
JUNCTION_MAX_MISS_PX = 90.0
JUNCTION_MIN_SPEED_PX_S = 120.0
JUNCTION_MAX_RESID_PX = 10.0
JUNCTION_EXISTING_GAP_S = 0.20
FLOOR_GEOMETRY_ENABLED = True
FLOOR_MARGIN_PADEL_M = 2.5
FLOOR_MARGIN_TENNIS_M = 8.0
TENNIS_CLEANUP_ENABLED = True
TENNIS_HIT_NMS_S = 0.45
# The frame windows above (V_SMOOTH, REFINE_WINDOW/FIT/GATE, MERGE_WINDOW,
# AUDIO_WINDOW) are durations tuned on ~30 fps footage — occlusion fills,
# smoothing spans and merge tolerances are physical-time phenomena, so
# higher-fps clips scale them by fscale = max(1, round(fps/REF_FPS)).
# REFINE_MIN_PTS stays a point count (fit degrees of freedom).
REF_FPS = 30.0


def _fscale(fps: float) -> int:
    return max(1, round(float(fps or REF_FPS) / REF_FPS))


def _velocities(coords: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame smoothed velocity (units of coords per second)."""
    n = len(coords)
    sm = V_SMOOTH * _fscale(fps)
    v = np.zeros_like(coords)
    for i in range(n):
        a, b = max(0, i - sm), min(n - 1, i + sm)
        if b > a:
            v[i] = (coords[b] - coords[a]) / ((b - a) / fps)
    return v


def refine_kink_frame(
    points: list,
    frame: int,
    lo: int | None = None,
    hi: int | None = None,
    accepted: list | None = None,
    fscale: int = 1,
    segment_bounds: tuple[int, int] | None = None,
) -> int:
    """Snap a detected event to the trajectory's true vertex (changepoint fit).

    Detected frames sit a few frames off true contact often enough to hurt
    everything downstream (stroke crops, speed fits, audio fusion): the
    classifier's probability plateaus under NMS, and the tracker's linear
    fill across the contact occlusion cuts the corner of the very kink being
    localized. For each candidate vertex c around `frame`, compare a single
    constant-velocity fit over the surrounding points against a two-line fit
    split at c: the split gain (SSE1 - SSE2) peaks where breaking the
    trajectory explains it best — the vertex. (Minimizing the split residual
    alone does NOT work: any candidate a full fit-window away from the
    vertex has two clean one-sided windows and beats the true vertex, where
    motion is fastest.) Interpolated fill points (accepted[f] falsy) are
    excluded from the fits. lo/hi bound the search so an event never crosses
    its neighbours. Returns the refined frame (the original when the
    neighbourhood is too sparse to fit).

    Gated on track quality: when every frame within REFINE_GATE of the event
    is a real detection, the classifier's own placement is already 97-99%
    within +/-1 frame (TrackNet eval) and refinement is a slight net negative
    — so it only runs where occlusion actually corrupted the vertex. On
    TrackNet tracks with a simulated +/-2-frame contact occlusion + linear
    fill, baseline timing drops to 0% within +/-1 frame (mean -2.2) and this
    refinement restores 84-88% with no events lost.
    """
    n = len(points)
    gate = REFINE_GATE * fscale
    window = REFINE_WINDOW * fscale
    fit_span = REFINE_FIT * fscale

    def real(f: int) -> bool:
        return (segment_bounds is None or segment_bounds[0] <= f <= segment_bounds[1]) and points[f] is not None and (accepted is None or accepted[f])

    if all(
        real(f)
        for f in range(max(0, frame - gate), min(n, frame + gate + 1))
    ):
        return frame
    lo = max(0, frame - window, lo if lo is not None else 0)
    hi = min(n - 1, frame + window, hi if hi is not None else n - 1)

    def fit(fs: list[int]) -> tuple[float, np.ndarray]:
        """Linear x(t), y(t) fit -> (summed squared residual, velocity px/frame)."""
        t = np.array(fs, dtype=np.float64)
        a = np.vstack([t - t[0], np.ones_like(t)]).T
        xy = np.array([points[f] for f in fs], dtype=np.float64)
        sol, res, _rank, _ = np.linalg.lstsq(a, xy, rcond=None)
        return float(res.sum()) if len(res) else 0.0, sol[0]

    best_frame, best_gain = frame, 0.0
    for c in range(lo, hi + 1):
        before = [f for f in range(max(0, c - fit_span), c + 1) if real(f)]
        after = [f for f in range(c, min(n, c + fit_span + 1)) if real(f)]
        if len(before) < REFINE_MIN_PTS or len(after) < REFINE_MIN_PTS:
            continue
        # the vertex being recovered is by definition inside/adjacent to the
        # occlusion fill — a candidate in a fully-real stretch is some other
        # kink (arc curvature, a neighbouring event), not this contact
        if all(
            real(f)
            for f in range(max(0, c - gate), min(n, c + gate + 1))
        ):
            continue
        sse_b, v_b = fit(before)
        sse_a, v_a = fit(after)
        split = sse_b + sse_a
        gain = fit(before + after[1:])[0] - split
        # a genuine contact makes the one-line fit several times worse than
        # the split; mere arc curvature does not — without this floor the
        # scan wanders onto curvature kinks whenever the true vertex is
        # unfittable (e.g. bounce and hit occluded close together)
        if gain < REFINE_MIN_RATIO * max(split, 1e-9) - split:
            continue
        # an event IS a velocity discontinuity: the fitted in/out velocities
        # must bend or jump. The SSE-ratio floor alone passes trivially on
        # clean near-linear stretches (split SSE ~ 0), which let candidates
        # drift onto gentle arc curvature when the true vertex was sparse.
        nb, na = float(np.linalg.norm(v_b)), float(np.linalg.norm(v_a))
        if nb < 1e-9 or na < 1e-9:
            continue
        bend = np.dot(v_b, v_a) / (nb * na) < np.cos(
            np.radians(REFINE_MIN_ANGLE_DEG)
        )
        jump = max(nb, na) >= SPEED_JUMP_RATIO * min(nb, na)
        if not (bend or jump):
            continue
        # slight preference for staying near the detection on flat gains
        gain *= 1.0 - 0.01 * abs(c - frame)
        if gain > best_gain:
            best_frame, best_gain = c, gain
    return best_frame


def audio_onset_frames(wav_path: Path, fps: float) -> list[int]:
    if not wav_path.exists():
        return []
    try:
        import librosa
    except ImportError:
        return []
    y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    return [int(round(t * fps)) for t in onsets]


def ray_hits_wall(
    uv: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
    spec,
    margin: float = 0.35,
) -> tuple | None:
    """Wall normal of the wall quad the camera ray through uv intersects,
    or None. Truthy exactly when a wall is plausible.

    A ball in contact with the glass lies ON a known 3D plane, so the ray-plane
    intersection recovers its true position there — immune to the ground-plane
    parallax that corrupts apparent court positions of airborne balls. The
    returned normal lets the caller demand kink kinematics that match the
    wall's orientation: any airborne ball's ray crosses SOME wall plane at a
    plausible height (its ground projection lands beyond the court, so the
    inside-court gate below never fires), which made this test alone fire on
    lob apexes and mid-court volleys (58% of fdae886c events were walls).
    """
    import cv2

    k_mat = np.asarray(camera_matrix, dtype=np.float64)
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = -r.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    uvn = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
    if dist_coeffs is not None:
        uvn = cv2.undistortPoints(
            uvn, k_mat, np.asarray(dist_coeffs, dtype=np.float64), P=k_mat
        )
    u, v = uvn.reshape(2)
    d = r.T @ (np.linalg.inv(k_mat) @ np.array([u, v, 1.0]))

    # Apparent ground point (ray-ground intersection): a second gate — a real
    # wall contact projects to the ground near/beyond that wall, while a
    # mid-court ball (whose ray may still cross a wall plane at some height)
    # projects far from it.
    p_ground = None
    if abs(d[2]) > 1e-9:
        tg = -cam[2] / d[2]
        if tg > 0:
            p_ground = cam + tg * d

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
        # extent along the wall + height bounds
        along = p[0] if abs(n[0]) < 0.5 else p[1]  # back walls span x, sides span y
        span = spec.width if abs(n[0]) < 0.5 else spec.length
        if not (-margin <= along <= span + margin):
            continue
        if not (-margin <= p[2] <= w.height + margin):
            continue
        if p_ground is not None and float(n @ (p_ground - o)) > 4.0:
            continue  # apparent ground point too far inside the court
        return (float(n[0]), float(n[1]), float(n[2]))
    return None


def detect_candidates(
    points: list,
    segments: list,
    fps: float,
    mapper=None,  # CourtMapper when calibrated
    spec_sport: str = "padel",
    pose: tuple | None = None,  # (camera_matrix, dist, rvec, tvec) when calibrated
) -> list[dict]:
    spec = get_spec(spec_sport)
    events: list[dict] = []
    vsm = V_SMOOTH * _fscale(fps)

    for s, e in segments:
        idx = [f for f in range(s, e + 1) if points[f] is not None]
        if len(idx) < 2 * vsm + 3:
            continue
        px = np.array([points[f] for f in idx], dtype=np.float64)

        court = None
        if mapper is not None:
            court = mapper.to_court(px)
            v_court = _velocities(court, fps)
            speed = np.linalg.norm(v_court, axis=1)
        v_img = _velocities(px, fps)
        speed_img = np.linalg.norm(v_img, axis=1)

        for i in range(vsm + 1, len(idx) - vsm - 1):
            f = idx[i]
            cand: dict | None = None

            # -- kink signals
            vy_pre_i, vy_post_i = v_img[i - 1, 1], v_img[i + 1, 1]
            # px/s threshold from m/s via local projection scale when calibrated
            if court is not None and speed[i] > 0.1:
                px_per_m = speed_img[i] / max(speed[i], 1e-6)
            else:
                px_per_m = 50.0
            vy_flip = (
                vy_pre_i > MIN_VY_MS * px_per_m and vy_post_i < -MIN_VY_MS * px_per_m
            )

            x_rev = y_rev = False
            x_cont = True
            if court is not None:
                vx_pre, vx_post = v_court[i - 1, 0], v_court[i + 1, 0]
                vy_pre, vy_post = v_court[i - 1, 1], v_court[i + 1, 1]
                x_rev = vx_pre * vx_post < 0 and min(abs(vx_pre), abs(vx_post)) > MIN_REV_MS
                y_rev = vy_pre * vy_post < 0 and min(abs(vy_pre), abs(vy_post)) > MIN_REV_MS
                # bounces preserve horizontal direction; hits usually change it
                x_cont = vx_pre * vx_post >= 0 or max(abs(vx_pre), abs(vx_post)) < MIN_REV_MS

            is_kink = vy_flip or x_rev or y_rev

            # 1. Wall bounce: kink whose image point lies on a wall quad (3D
            # test) AND whose reversal matches that wall's orientation — a
            # side glass reverses court x, a back glass reverses court y. A
            # bare vy flip is an apex / floor-bounce signature, not a wall
            # (labeled-sample eval 2026-07-21: without this, lob apexes and
            # arcs whose rays cross a wall plane all fired wall_bounce).
            wall_n = (
                ray_hits_wall(px[i], *pose, spec=spec)
                if is_kink and pose is not None else None
            )
            wall_dir_ok = wall_n is not None and (
                x_rev if abs(wall_n[0]) > 0.5 else y_rev
            )
            if wall_dir_ok:
                cand = {"type": "wall_bounce", "confidence": 0.7}
            # 2. Floor bounce: falling->rising flip with horizontal continuity
            elif vy_flip and x_cont:
                cand = {"type": "floor_bounce", "confidence": 0.6}
            # 3. Hit: any other kink with real magnitude
            elif is_kink:
                cand = {"type": "hit", "confidence": 0.6}
            # 4. Speed jump without a direction kink (fast volley redirect)
            elif court is not None and (
                speed[i + 1] > speed[i - 1] * SPEED_JUMP_RATIO
                and speed[i + 1] - speed[i - 1] > 4.0
            ):
                cand = {"type": "hit", "confidence": 0.4}

            if cand:
                cand["frame"] = f
                if court is not None:
                    cand["court_x"], cand["court_y"] = float(court[i, 0]), float(court[i, 1])
                events.append(cand)

    # Merge candidates within MERGE_WINDOW frames; keep the higher-confidence one,
    # preferring wall/hit classification over floor_bounce on ties.
    rank = {"wall_bounce": 2, "hit": 2, "floor_bounce": 1}
    events.sort(key=lambda ev: ev["frame"])
    merged: list[dict] = []
    merge_win = MERGE_WINDOW * _fscale(fps)
    for ev in events:
        if merged and ev["frame"] - merged[-1]["frame"] < merge_win:
            prev = merged[-1]
            if (ev["confidence"], rank[ev["type"]]) > (prev["confidence"], rank[prev["type"]]):
                merged[-1] = ev
        else:
            merged.append(ev)
    return merged


def fuse_audio(
    events: list[dict], onset_frames: list[int], fscale: int = 1
) -> None:
    """Boost confidence of events with a nearby audio transient, in place."""
    if not onset_frames:
        return
    onsets = np.array(onset_frames)
    window = AUDIO_WINDOW * fscale
    for ev in events:
        near = np.min(np.abs(onsets - ev["frame"])) if len(onsets) else 999
        if near <= window:
            boost = 0.3 if ev["type"] == "hit" else 0.15
            ev["confidence"] = min(1.0, ev["confidence"] + boost)


def suppress_reviewed(
    events: list[dict], reviewed_frames, tol: int = REVIEW_TOL
) -> list[dict]:
    """Drop auto events that land on a human-reviewed moment.

    A reviewed row (confirmed, re-typed, or rejected) owns its
    neighbourhood: without this, re-analysis re-creates the very event the
    human rejected, or duplicates the one they confirmed. The tolerance
    covers refine_kink_frame nudging an event a frame or two.
    """
    if not reviewed_frames:
        return events
    frames = sorted(reviewed_frames)
    idx = np.array(frames)
    return [
        ev for ev in events
        if np.min(np.abs(idx - ev["frame"])) > tol
    ]


def drop_handling_touches(
    events: list[dict], points: list, width: float, fps: float,
    accepted: list | None = None,
    protected_frames: set[int] | None = None,
    *, track_spans: list | None = None, break_frames=(),
    departure_evidence=None, departure_audit=None,
) -> tuple[list[dict], int]:
    """Remove between-point ball-handling events (see HANDLING_* notes).

    A chain of HANDLING_MIN_HITS+ consecutive same-pid hits whose every
    link keeps the ball local is a player bouncing/carrying the ball, not
    play. All its hits are dropped — except a final touch that launches
    the ball into flight (a serve growing out of the handling stretch) —
    along with the floor/wall bounces between dropped touches (the
    keepy-up bounces). Attribution gaps break chains, so this only fires
    where identity evidence is consecutive and solid. Supplied track identity
    spans and video cuts bound both chain links and outgoing-flight evidence.
    """
    hits = [ev for ev in events if ev["type"] == "hit"]
    protected_frames = protected_frames or set()
    max_travel = HANDLING_TRAVEL_FRAC * width
    max_gap = int(HANDLING_MAX_GAP_S * fps)

    def travel(a: int, b: int) -> float | None:
        """Max ball displacement from its position at frame a over (a, b]."""
        if a >= len(points) or points[a] is None:
            return None
        if (any(a < cut <= b for cut in break_frames)
                or track_spans is not None and not any(
                    start <= a <= b <= end for start, end in track_spans)):
            return None
        p0 = points[a]
        observed = [f for f in range(a, min(b+1, len(points)))
                    if points[f] is not None and (accepted is None or accepted[f])]
        if len(observed) < max(3, .6 * (b-a+1)):
            return None  # missing flight is not evidence that the ball stayed local
        best = None
        for f in range(a + 1, min(b + 1, len(points))):
            if points[f] is not None and (accepted is None or accepted[f]):
                d = float(np.hypot(points[f][0] - p0[0], points[f][1] - p0[1]))
                best = d if best is None else max(best, d)
        return best

    chains: list[list[int]] = []
    cur = [0] if hits else []
    for i in range(1, len(hits)):
        a, b = hits[i - 1], hits[i]
        t = travel(a["frame"], b["frame"])
        if (
            a.get("player_id")
            and a["frame"] not in protected_frames and b["frame"] not in protected_frames
            and a.get("player_id") == b.get("player_id")
            and b["frame"] - a["frame"] <= max_gap
            and t is not None
            and t < max_travel
        ):
            cur.append(i)
        else:
            if len(cur) >= HANDLING_MIN_HITS:
                chains.append(cur)
            cur = [i]
    if len(cur) >= HANDLING_MIN_HITS:
        chains.append(cur)

    drop: set[int] = set()
    spans: list[tuple[int, int]] = []
    for chain in chains:
        last = hits[chain[-1]]["frame"]
        nxt = hits[chain[-1] + 1]["frame"] if chain[-1] + 1 < len(hits) \
            else last + max_gap
        t_out = travel(last, nxt)
        launches = t_out is not None and t_out >= max_travel
        departure_protected = False
        if not launches and t_out is not None and departure_evidence is not None:
            evidence = departure_evidence(hits[chain[-1]], nxt)
            if evidence is not None:
                departure_protected = True
                if departure_audit is not None:
                    departure_audit.append(dict(evidence,
                        chain_frames=[hits[i]['frame'] for i in chain],
                        outgoing_travel_px=t_out, handling_travel_threshold_px=max_travel))
        # An occluded outgoing flight could be a serve. Missing evidence
        # cannot justify deleting the last touch in the chain.
        doomed = chain[:-1] if launches or t_out is None else chain
        drop.update(hits[i]["frame"] for i in doomed)
        if departure_protected:
            drop.discard(last)
        # Opponent-departure evidence supports the final hit only. Preserve the
        # original handling span for earlier bounce suppression; shortening it
        # would also resurrect unrelated floor/wall hypotheses in the prefix.
        if len(doomed) >= 2:
            spans.append((hits[doomed[0]]["frame"], hits[doomed[-1]]["frame"]))

    out = []
    dropped = 0
    for ev in events:
        if (ev["type"] == "hit" and ev["frame"] in drop) or (
            ev["type"] in ("floor_bounce", "wall_bounce")
            and any(s < ev["frame"] < e for s, e in spans)
        ):
            dropped += 1
            continue
        out.append(ev)
    return out, dropped


def fit_poly_trajectory(
    points: list, frames: list[int], deg: int = 2
) -> tuple[Callable[[float], np.ndarray], Callable[[float], np.ndarray], float]:
    """Fit a degree-`deg` polynomial (fallback linear if < deg+2 pts) to image
    points over `frames`. Returns `(pos_fn, vel_fn, rms_px)` evaluated at any
    frame index."""
    t = np.asarray(frames, dtype=np.float64)
    p = np.asarray([points[f] for f in frames], dtype=np.float64)
    d = deg if len(frames) >= deg + 2 else 1
    t0 = float(t.mean())
    dt = t - t0
    if d == 2:
        a_mat = np.column_stack([np.ones_like(dt), dt, dt * dt])
    else:
        a_mat = np.column_stack([np.ones_like(dt), dt])
    coef, *_ = np.linalg.lstsq(a_mat, p, rcond=None)
    resid = p - a_mat @ coef
    rms = float(np.sqrt((resid ** 2).sum(axis=1).mean()))

    def pos(tf: float) -> np.ndarray:
        x = tf - t0
        return coef[0] + coef[1] * x + (coef[2] * x * x if d == 2 else 0.0)

    def vel(tf: float) -> np.ndarray:
        x = tf - t0
        return coef[1] + (2.0 * coef[2] * x if d == 2 else 0.0)

    return pos, vel, rms


def _frame_scale(track: dict) -> float:
    w = float(track.get("width") or 1920.0)
    h = float(track.get("height") or 1080.0)
    return max(w, h) / 1920.0


def stitch_reversal_segments(track: dict, max_gap_s: float = STITCH_MAX_GAP_S) -> list[list[int]]:
    """Bridge adjacent tracker segments split across a sharp contact reversal.

    When a hard near-court strike reverses ball velocity, constant-velocity
    gating often splits the track with a 0-3 frame gap even though detections
    exist continuously on both sides. Padding those splits with None blinds
    EventClassifier.scan to the real contact AND triggers phantom hits 5-10
    frames inside the segment. Returning stitched spans strictly for event
    scanning lets the classifier see the real turn without altering
    `track["segments"]`.
    """
    pts = track.get("points_raw") or track["points"]
    segs = track.get("segments") or []
    cuts = set(track.get("break_frames") or [])
    fps = float(track.get("fps") or REF_FPS)
    scale = _frame_scale(track)
    max_gap = max(1, int(round(max_gap_s * fps)))
    if not segs:
        return []
    merged: list[list[int]] = [list(segs[0])]
    for s2, e2 in segs[1:]:
        s1, e1 = merged[-1]
        gap = s2 - e1
        if (
            1 <= gap <= max_gap
            and not any(e1 < c <= s2 for c in cuts)
            and 0 <= e1 < len(pts) and 0 <= s2 < len(pts)
            and pts[e1] is not None and pts[s2] is not None
        ):
            dist = float(np.hypot(pts[s2][0] - pts[e1][0], pts[s2][1] - pts[e1][1])) / scale
            if dist <= 110.0 + 55.0 * (gap - 1):
                merged[-1][1] = e2
                continue
        merged.append([s2, e2])
    return merged


def propose_segment_junctions(
    track: dict,
    existing_events: list[dict],
    mapper=None,
) -> list[dict]:
    """Propose `hit` contacts where consecutive track segments meet inside a gap.

    Hard strikes and off-frame deflections often break `_associate` into two
    segments; `EventClassifier.scan` pads segment boundaries with None, so its
    turn/velocity features are NaN there. Fits quadratic projective curves
    (falling back to linear with 3 points) to the trailing accepted points of
    segment A and leading accepted points of segment B, then intersects their
    boundary tangents; proposes a hit when they turn sharply and meet inside
    the gap with no existing event nearby.
    """
    pts = track.get("points_raw") or track["points"]
    acc = track.get("accepted") or [p is not None for p in pts]
    segs = track.get("segments") or []
    cuts = set(track.get("break_frames") or [])
    fps = float(track.get("fps") or REF_FPS)
    scale = _frame_scale(track)
    max_gap = int(round(JUNCTION_MAX_GAP_S * fps))
    fit_span = max(5, int(round(0.28 * fps)))
    existing_f = [e["frame"] for e in existing_events]
    gap_ex = JUNCTION_EXISTING_GAP_S * fps

    proposals: list[dict] = []
    for (s1, e1), (s2, e2) in zip(segs, segs[1:]):
        gap = s2 - e1
        if gap <= 0 or gap > max_gap:
            continue
        if any(e1 < c <= s2 for c in cuts):
            continue
        left = [f for f in range(max(s1, e1 - fit_span), e1 + 1) if pts[f] is not None and acc[f]][-7:]
        right = [f for f in range(s2, min(e2, s2 + fit_span) + 1) if pts[f] is not None and acc[f]][:7]
        if len(left) < 3 or len(right) < 3:
            continue
        pos_l, vel_l, rl = fit_poly_trajectory(pts, left, deg=2)
        pos_r, vel_r, rr = fit_poly_trajectory(pts, right, deg=2)
        if max(rl, rr) > JUNCTION_MAX_RESID_PX * scale:
            continue
        a, b = left[-1], right[0]
        vl, vr = vel_l(a), vel_r(b)
        sl = float(np.linalg.norm(vl)) * fps / scale
        sr = float(np.linalg.norm(vr)) * fps / scale
        if min(sl, sr) < JUNCTION_MIN_SPEED_PX_S:
            continue
        cosang = float(np.dot(vl, vr) / max(1e-9, np.linalg.norm(vl) * np.linalg.norm(vr)))
        ang = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
        if ang < JUNCTION_MIN_TURN_DEG:
            continue
        pa, pb = pos_l(a), pos_r(b)
        c0 = (pa - vl * a) - (pb - vr * b)
        dv = vl - vr
        d2 = float(np.dot(dv, dv))
        if d2 < 1e-9:
            continue
        t_star = -float(np.dot(c0, dv)) / d2
        if not (a - 2 <= t_star <= b + 2):
            continue
        miss = float(np.linalg.norm(c0 + dv * t_star)) / scale
        if miss > JUNCTION_MAX_MISS_PX:
            continue
        f_star = int(round(np.clip(t_star, 0, len(pts) - 1)))
        if any(abs(f_star - ef) <= gap_ex for ef in existing_f):
            continue
        vtx = ((pa + vl * (t_star - a)) + (pb + vr * (t_star - b))) / 2.0
        ev: dict = {"frame": f_star, "type": "hit", "confidence": 0.80}
        if mapper is not None:
            c = mapper.to_court(np.array([vtx]))
            ev["court_x"], ev["court_y"] = float(c[0, 0]), float(c[0, 1])
        proposals.append(ev)
        existing_f.append(f_star)
    return proposals


def enforce_floor_geometry(
    events: list[dict],
    track: dict,
    mapper,
    spec,
    sport: str,
) -> tuple[list[dict], list[dict]]:
    """Enforce vertical bounce kinematics and ground-plane bounds on `floor_bounce`.

    A true floor bounce sits at z=0 (so homography projection lands inside/near
    the court) and must decelerate downward / reverse upward (`vy_out < vy_in`).
    Airborne hits misclassified as `floor_bounce` project far past the court
    bounds; on padel (walled court, 0/54 true train bounces > 2m out vs 8/14
    hit->floor errors) retyping them to `hit` cuts type errors in half.
    """
    pts = track.get("points_raw") or track["points"]
    fps = float(track.get("fps") or REF_FPS)
    k = _fscale(fps)
    margin = FLOOR_MARGIN_PADEL_M if sport == "padel" else FLOOR_MARGIN_TENNIS_M
    existing_hits = [e["frame"] for e in events if e["type"] == "hit"]

    out: list[dict] = []
    audit: list[dict] = []
    for ev in events:
        if ev["type"] != "floor_bounce":
            out.append(ev)
            continue
        f = ev["frame"]
        if not (0 <= f < len(pts)) or pts[f] is None:
            out.append(ev)
            continue
        out_m = 0.0
        if mapper is not None:
            c = mapper.to_court(np.array([pts[f]]))[0]
            out_m = max(
                0.0,
                -float(c[0]),
                float(c[0]) - spec.width,
                -float(c[1]),
                float(c[1]) - spec.length,
            )
        pre = [g for g in range(max(0, f - 3 * k), f) if pts[g] is not None]
        post = [g for g in range(f + 1, min(len(pts), f + 3 * k + 1)) if pts[g] is not None]
        bad_vy = False
        turn_deg = 0.0
        if pre and post:
            vy_in = (pts[f][1] - pts[pre[0]][1]) / ((f - pre[0]) / k)
            vy_out = (pts[post[-1]][1] - pts[f][1]) / ((post[-1] - f) / k)
            if vy_out >= vy_in:
                bad_vy = True
            v1 = np.subtract(pts[f], pts[pre[0]])
            v2 = np.subtract(pts[post[-1]], pts[f])
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                turn_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))))
        if out_m > margin:
            if sport == "padel" or (
                not bad_vy
                and turn_deg >= 30.0
                and not any(abs(hf - f) <= TENNIS_HIT_NMS_S * fps for hf in existing_hits)
            ):
                new_ev = dict(ev, type="hit")
                out.append(new_ev)
                existing_hits.append(f)
                audit.append({"frame": f, "action": "retyped_to_hit", "out_m": round(out_m, 2)})
            else:
                audit.append({"frame": f, "action": "dropped_out_of_court", "out_m": round(out_m, 2)})
        elif bad_vy:
            audit.append({"frame": f, "action": "dropped_invalid_vy"})
        else:
            out.append(ev)
    return out, audit


def clean_tennis_events(
    events: list[dict],
    track: dict,
    protected_frames: set[int] = frozenset(),
) -> tuple[list[dict], list[dict]]:
    """Remove smooth-arc false hits, distractor jitter bursts, and duplicate
    hits (< 0.45 s apart) on tennis clips."""
    pts = track.get("points_raw") or track["points"]
    acc = track.get("accepted") or [p is not None for p in pts]
    fps = float(track.get("fps") or REF_FPS)
    width = float(track.get("width") or 1920.0)
    scale = _frame_scale(track)
    k = _fscale(fps)
    r4 = max(4, int(round(0.4 * fps)))

    stage1: list[dict] = []
    audit: list[dict] = []
    for ev in events:
        f = ev["frame"]
        if ev["type"] == "hit" and f not in protected_frames:
            # 1. Smooth observed arc without contact kink (unclipped by neighbor FPs)
            win = [g for g in range(max(0, f - 4 * k), min(len(pts), f + 4 * k + 1)) if pts[g] is not None and acc[g]]
            pre = [g for g in win if g < f]
            post = [g for g in win if g > f]
            if len(pre) >= 3 and len(post) >= 3 and len(win) >= 7:
                _, _, rms = fit_poly_trajectory(pts, win, deg=2)
                _, vl, _ = fit_poly_trajectory(pts, pre[-3:], deg=1)
                _, vr, _ = fit_poly_trajectory(pts, post[:3], deg=1)
                v1, v2 = vl(f), vr(f)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / max(1e-9, n1 * n2), -1.0, 1.0))))
                sr = max(n1, n2) / max(1e-9, min(n1, n2))
                if rms <= 2.2 * scale and ang < 18.0 and sr < 1.4:
                    audit.append({"frame": f, "action": "dropped_smooth_arc", "rms": round(rms, 2), "ang": round(ang, 1)})
                    continue
            # 2. Stationary distractor jitter burst (tiny spatial span + very low speed)
            w_pts = [pts[g] for g in range(max(0, f - r4), min(len(pts), f + r4 + 1)) if pts[g] is not None]
            if len(w_pts) >= max(6, int(round(0.35 * fps))):
                arr = np.asarray(w_pts, dtype=np.float64)
                span = float(np.hypot(np.ptp(arr[:, 0]), np.ptp(arr[:, 1])))
                step_d = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
                max_sp = float(np.percentile(step_d, 90)) * fps / scale if len(step_d) else 0.0
                if span < 0.03 * width and max_sp < 120.0:
                    audit.append({"frame": f, "action": "dropped_jitter_cluster", "span_px": round(span, 1)})
                    continue
        stage1.append(ev)

    # 3. Duplicate-hit NMS (tennis rally exchanges exceed 0.45 s)
    keep: list[dict] = []
    for ev in sorted(stage1, key=lambda z: -float(z.get("confidence") or 0.0)):
        if ev["type"] == "hit" and any(
            x["type"] == "hit" and abs(x["frame"] - ev["frame"]) <= TENNIS_HIT_NMS_S * fps
            for x in keep
        ):
            audit.append({"frame": ev["frame"], "action": "dropped_hit_nms"})
            continue
        keep.append(ev)
    keep.sort(key=lambda z: z["frame"])
    return keep, audit


def contact_fit_bounds(segment, event_frames, index):
    """Exclude neighboring contacts from the observations supporting a fit."""
    first, last = segment
    if index:
        first = max(first, event_frames[index-1]+1)
    if index+1 < len(event_frames):
        last = min(last, event_frames[index+1]-1)
    return first, last


def run(clip_id: str, on_progress: Callable[[float], None], *, experimental_wall_continuity: bool = False,
        experimental_handling_boundaries: bool = False,
        experimental_peak_boundary: bool = False,
        experimental_contact_fit_bounds: bool = False,
        experimental_observed_floor_bounds: bool = False,
        experimental_late_floor_timing: bool = False,
        experimental_overhead_gaps: bool = False,
        experimental_perspective_floor: bool = False,
        experimental_pre_hit_floor: bool = False,
        experimental_stable_hit_timing: bool = False,
        experimental_departure_contacts: bool = False,
        experimental_side_wall_typing: bool = False,
        experimental_wall_floor_sequence: bool = False,
        experimental_handling_departures: bool = False,
        experimental_service_departures: bool = False,
        experimental_low_volleys: bool = False,
        experimental_corroborated_floors: bool = False,
        experimental_launch_apexes: bool = False,
        experimental_racket_wall_conflicts: bool = False,
        experimental_release_apexes: bool = False,
        experimental_floor_apexes: bool = False,
        experimental_boundary_hits: bool = False,
        experimental_service_boundary_hits: bool = False,
        experimental_service_boundary_speeds: bool = False,
        experimental_service_apexes: bool = False,
        experimental_receiver_returns: bool = False,
        experimental_player_context_filter: bool = False) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    on_progress(0.1)

    mapper = None
    pose = None
    sport = "padel"
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        if cal:
            res = json.loads(cal.result_json)
            mapper = CourtMapper(res)
            sport = cal.sport
            if res.get("camera_matrix"):
                pose = (
                    np.array(res["camera_matrix"]),
                    np.array(res.get("dist_coeffs") or [0, 0, 0, 0, 0]),
                    np.array(res["rvec"]),
                    np.array(res["tvec"]),
                )

    # Use pre-smoothing points: smoothing rounds off the very kinks we detect.
    pts = track.get("points_raw") or track["points"]
    kinematic = detect_candidates(
        pts, track["segments"], track["fps"], mapper, sport, pose,
    )

    # Learned classifier takes over hit/floor typing when its model exists
    # (per-sport weights: padel clips get the PT100-fine-tuned model); the
    # pose-based wall test stays geometric (the classifier has no wall
    # class). Kinematic candidates remain the fallback.
    from courtlens.models_ml.event_classifier import EventClassifier, model_path_for

    model_path = model_path_for(sport)
    suppressed_peaks = []
    racket_wall_changes = []
    unused_wall_kinks = []  # wall readings excluded by WALL_SOURCES (rally activity only)
    classifier = None
    if EventClassifier.available(model_path):
        classifier = EventClassifier(model_path)
        scan_segments = (
            stitch_reversal_segments(track)
            if STITCH_REVERSAL_SEGMENTS
            else track["segments"]
        )
        learned = classifier.scan(
            pts, scan_segments, track["width"], fps=track["fps"],
            suppressed_peaks=suppressed_peaks if sport == 'padel' else None,
            experimental_peak_boundary=experimental_peak_boundary,
        )
        # The 4-class padel model emits learned wall_bounce events; the
        # geometric ray test now serves as their location veto (a wall can
        # only exist where the image ray meets a wall plane) instead of
        # being the sole wall source.
        l_walls = [
            ev for ev in learned
            if ev["type"] == "wall_bounce"
            and (
                pose is None
                or ray_hits_wall(pts[ev["frame"]], *pose, spec=get_spec(sport))
                is not None
            )
        ]
        learned = [ev for ev in learned if ev["type"] != "wall_bounce"]
        unused_wall_kinks = sorted(
            ([ev["frame"] for ev in kinematic if ev["type"] == "wall_bounce"] if "kinematic" not in WALL_SOURCES else [])
            + ([ev["frame"] for ev in l_walls] if "learned" not in WALL_SOURCES else []))
        # wall pool: kinematic guesses (fixed conf 0.7) + vetoed learned
        # walls, deduped within +-3 frames keeping the higher confidence
        wall_win = WALL_DEDUPE_FRAMES * _fscale(track["fps"])
        walls = sorted(
            ([ev for ev in kinematic if ev["type"] == "wall_bounce"] if "kinematic" in WALL_SOURCES else [])
            + (l_walls if "learned" in WALL_SOURCES else []),
            key=lambda ev: (ev["frame"], -ev["confidence"]),
        )
        deduped_walls: list[dict] = []
        for w in walls:
            near = next(
                (d for d in deduped_walls if abs(d["frame"] - w["frame"]) <= wall_win),
                None,
            )
            if near is None:
                deduped_walls.append(w)
            elif w["confidence"] > near["confidence"]:
                deduped_walls[deduped_walls.index(near)] = w
        # One kink, two readings: wall vs learned hit/bounce. Higher
        # confidence wins — a confident learned hit/bounce at the same kink
        # means the ray merely crossed a wall plane (racket contacts and
        # serve bounces did this constantly; the wall used to win
        # unconditionally and ate them).
        if experimental_racket_wall_conflicts and sport == 'padel' and (cdir/'players.json').exists():
            from courtlens.pipeline.racket_wall_conflicts import resolve_racket_wall_conflicts
            merge_players = json.loads((cdir/'players.json').read_text())
            deduped_walls, racket_wall_changes = resolve_racket_wall_conflicts(
                deduped_walls, learned, track,
                {int(f): ps for f, ps in merge_players['frames'].items()}, merge_players['stride'])
        kept_walls = [
            w for w in deduped_walls
            if not any(
                abs(ev["frame"] - w["frame"]) <= wall_win
                and ev["confidence"] > w["confidence"]
                for ev in learned
            )
        ]
        merged: list[dict] = list(kept_walls)
        for ev in learned:
            near_wall = any(
                abs(ev["frame"] - w["frame"]) <= wall_win for w in kept_walls
            )
            if not near_wall:
                merged.append(ev)
        merged.sort(key=lambda ev: ev["frame"])
        # attach court positions for events that lack them
        if mapper is not None:
            import numpy as _np

            for ev in merged:
                if "court_x" not in ev and pts[ev["frame"]] is not None:
                    c = mapper.to_court(_np.array([pts[ev["frame"]]]))
                    ev["court_x"], ev["court_y"] = float(c[0, 0]), float(c[0, 1])
        events = merged
    else:
        events = kinematic

    # Snap detected frames to the trajectory vertex where the tracker's
    # occlusion fill corrupted it (racket contact usually hides the ball for
    # a few frames, and the linear fill cuts the corner of the kink, so
    # detections land 2-6 frames off true contact). Neighbour midpoints
    # bound each search so events never swap order or share a kink.
    accepted = track.get("accepted")
    fscale = _fscale(track["fps"])
    events.sort(key=lambda ev: ev["frame"])
    fit_event_frames = [ev['frame'] for ev in events]
    late_floor_proposals = []
    moved = 0
    for i, ev in enumerate(events):
        lo = None if i == 0 else (events[i - 1]["frame"] + ev["frame"]) // 2 + 1
        hi = (
            None
            if i == len(events) - 1
            else (ev["frame"] + events[i + 1]["frame"]) // 2
        )
        bounds = next(((s, e) for s, e in track["segments"] if s <= ev["frame"] <= e), None)
        peak = ev['frame']
        late_target = None
        if (experimental_late_floor_timing and bounds is not None
                and ev['type'] == 'floor_bounce' and ev.get('confidence', 0) >= .9
                and accepted is not None and accepted[peak] and pts[peak] is not None):
            limited = contact_fit_bounds(bounds, fit_event_frames, i)
            bounded = refine_kink_frame(pts, peak, lo, hi, accepted, fscale, limited)
            if bounded == peak:
                late_target = peak
        observed_floor = (experimental_observed_floor_bounds
            and ev['type'] == 'floor_bounce' and ev.get('confidence', 0) >= .9
            and accepted is not None and accepted[ev['frame']]
            and pts[ev['frame']] is not None)
        if (experimental_contact_fit_bounds or observed_floor) and bounds is not None:
            # Search bounds alone do not isolate a fit: its supporting samples
            # must also stop before another contact changes ball velocity.
            bounds = contact_fit_bounds(bounds, fit_event_frames, i)
        f = refine_kink_frame(pts, ev["frame"], lo, hi, accepted, fscale, bounds)
        if late_target is not None and late_target != f:
            late_floor_proposals.append(dict(event=ev, frame=late_target,
                previous_frame=f, original_confidence=ev['confidence'],
                fit_bounds=list(limited), source='inferred',
                reason='observed_floor_peak_preserved_after_context'))
        if f != ev["frame"]:
            ev["frame"] = f
            moved += 1
            if mapper is not None and pts[f] is not None:
                c = mapper.to_court(np.array([pts[f]]))
                ev["court_x"], ev["court_y"] = float(c[0, 0]), float(c[0, 1])
    if moved:
        print(f"[detect_events] {clip_id}: refined {moved} event frames")
        # events refined onto (nearly) the same vertex are one physical kink
        deduped: list[dict] = []
        for ev in events:
            if deduped and ev["frame"] - deduped[-1]["frame"] <= KINK_DEDUPE_FRAMES * fscale:
                prev = deduped[-1]
                if (ev["confidence"], ev["type"] == "hit") > (
                    prev["confidence"], prev["type"] == "hit"
                ):
                    deduped[-1] = ev
            else:
                deduped.append(ev)
        events = deduped
    on_progress(0.5)
    fuse_audio(events, audio_onset_frames(cdir / "audio.wav", track["fps"]), fscale)

    # Hit attribution: side of the nearest detected player (when the
    # detect_players artifact exists). Resolves per-side stats and helps the
    # hit-vs-bounce ambiguity downstream.
    players_file = cdir / "players.json"
    service_context = []
    racket_launches = []
    retyped = []
    floor_retyped = []
    boundary_hit_changes = []
    before_context = [dict(ev) for ev in events]
    from courtlens.pipeline.contact_context import attribute_hits, recover_padel_serves, resolve_racket_bounces, resolve_floor_hits, filter_hit_evidence
    if players_file.exists():
        pdata = json.loads(players_file.read_text())
        pframes = {int(k): v for k, v in pdata["frames"].items()}
        stride = pdata.get("stride", 3)
        spec = get_spec(sport)
        if (experimental_boundary_hits or experimental_service_boundary_hits) and sport == 'padel':
            from courtlens.pipeline.boundary_hits import recover_boundary_hits
            recovered, boundary_hit_changes = recover_boundary_hits(
                events, track, pframes, stride, classifier,
                service_geometry=(spec.length/2, spec.serve_min_from_net)
                if experimental_service_boundary_hits else None)
            events = sorted(events + recovered, key=lambda ev: ev['frame'])
            before_context = [dict(ev) for ev in events]
        retyped = resolve_racket_bounces(events, track, pframes, stride)
        attribute_hits(events, pts, pframes, stride, spec.length/2)
        if sport == "padel":
            recovered, service_context = recover_padel_serves(
                events, track, pframes, stride, spec.length/2, spec.serve_min_from_net)
            events = sorted(events + recovered, key=lambda ev: ev["frame"])
            from courtlens.pipeline.racket_launch import recover_racket_launches
            recovered, racket_launches = recover_racket_launches(
                events, track, pframes, stride, spec.length/2, spec.serve_min_from_net)
            events = sorted(events + recovered, key=lambda ev: ev['frame'])

    events, hit_evidence = filter_hit_evidence(
        events, track, {c['frame'] for c in retyped + service_context + racket_launches})

    handling_departures = []
    service_departures = []
    if players_file.exists():
        departure_evidence = None
        if experimental_handling_departures:
            from courtlens.pipeline.handling_departures import observed_opponent_departure
            departure_evidence = lambda event, nxt: observed_opponent_departure(
                event, nxt, track, pframes, stride, spec.length/2)
        before_handling = [dict(e) for e in events]
        events, n_handling = drop_handling_touches(
            events, pts, track["width"], track["fps"], track.get("accepted"),
            {c["frame"] for c in retyped + service_context + racket_launches},
            track_spans=track.get('segments') if experimental_handling_boundaries else None,
            break_frames=(track.get('break_frames', []) if experimental_handling_boundaries else [])
                         + track.get('identity_break_frames', []),
            departure_evidence=departure_evidence, departure_audit=handling_departures,
        )
        if n_handling:
            print(f"[detect_events] {clip_id}: dropped {n_handling} "
                  f"between-point handling events")
        if experimental_service_departures and sport == 'padel':
            from courtlens.pipeline.service_departures import restore_service_departures
            events, service_departures = restore_service_departures(
                before_handling, events, track, pframes, stride,
                spec.length/2, spec.serve_min_from_net)
            service_context.extend(service_departures)
        # Reclassify only candidates that survive the handling context. Doing
        # this earlier can break a handling chain and resurrect spurious events.
        floor_retyped = resolve_floor_hits(events, track, pframes, stride, mapper, spec)
        events.sort(key=lambda ev: ev['frame'])

    # Improve detections stuck on observed edges of short contact occlusions.
    # Work after classification/handling so timing cannot resurrect candidates.
    from courtlens.pipeline.contact_timing import refine_occluded_contact
    from courtlens.pipeline.trajectory import observation_spans
    timing_changes = []
    original_frames = [ev['frame'] for ev in events]
    spans = observation_spans(track, len(pts))
    for i, ev in enumerate(events):
        if ev['type'] != 'hit':
            continue
        f = ev['frame']
        bounds = next(((a,b) for a,b in spans if a <= f <= b), None)
        if bounds is None:
            continue
        prev = original_frames[i-1] if i else bounds[0]-1
        nxt = original_frames[i+1] if i+1 < len(events) else bounds[1]+1
        refined, audit = refine_occluded_contact(
            pts, accepted, f, track['fps'], track['width'],
            (max(bounds[0],prev+1),min(bounds[1],nxt-1)),
            (prev+f)//2+1, (nxt+f)//2)
        if audit is not None:
            ev['frame'] = refined
            ev.pop('court_x', None); ev.pop('court_y', None)
            if mapper is not None:
                # Inferred contact location; never insert it into the observed
                # track. Event court coordinates retain their ground assumption.
                ground = mapper.to_court(np.asarray([audit['contact_image_px']]))[0]
                ev['court_x'], ev['court_y'] = map(float, ground)
            timing_changes.append(audit)
    wrist_holds = []
    unreachable_hits = []
    recovered_floors = []
    if sport == 'padel' and players_file.exists():
        from courtlens.pipeline.contact_context import filter_wrist_holds, filter_unreachable_hits
        timing_map = {c['previous_frame']: c['frame'] for c in timing_changes}
        events, wrist_holds = filter_wrist_holds(events, track, pframes, stride,
            {timing_map.get(c['frame'], c['frame']) for c in service_context})
        events, unreachable_hits = filter_unreachable_hits(events, track, pframes,
            {timing_map.get(c['frame'], c['frame']) for c in service_context})
        from courtlens.pipeline.contact_context import recover_suppressed_floors
        additions, recovered_floors = recover_suppressed_floors(
            events, suppressed_peaks, track, pframes, stride, mapper, spec)
        events = sorted(events+additions, key=lambda e: e['frame'])
    smooth_walls = []
    if sport == 'padel' and experimental_wall_continuity:
        from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes
        events, smooth_walls = filter_smooth_wall_apexes(events, track)
    # Defer raw-corroborated rejections until contextual classification ends.
    # Removing a hit earlier can join unrelated same-player handling chains
    # and erase neighboring real strokes and bounces.
    raw_file = cdir / 'ball_raw.json'
    if raw_file.exists():
        raw_candidates = json.loads(raw_file.read_text()).get('candidates')
        timing_map = {c['previous_frame']: c['frame'] for c in timing_changes}
        events, raw_hit_evidence = filter_hit_evidence(events, track,
            {timing_map.get(c['frame'], c['frame'])
             for c in retyped + service_context + racket_launches},
            candidates=raw_candidates, corroboration_only=True)
        hit_evidence.extend(raw_hit_evidence)
    late_floor_changes = []
    if experimental_late_floor_timing:
        from courtlens.pipeline.floor_timing import apply_late_floor_timing
        late_floor_changes = apply_late_floor_timing(events, late_floor_proposals, pts, mapper)
    overhead_gap_changes = []
    if experimental_overhead_gaps and sport == "padel" and players_file.exists():
        from courtlens.pipeline.overhead_gaps import recover_overhead_gaps
        events, overhead_gap_changes = recover_overhead_gaps(events, track, pframes, stride)
    perspective_floor_changes = []
    if experimental_perspective_floor and sport == "padel" and players_file.exists():
        from courtlens.pipeline.perspective_floor import recover_perspective_floors
        additions, perspective_floor_changes = recover_perspective_floors(
            events, track, pframes, stride, mapper, spec)
        events = sorted(events + additions, key=lambda e: e["frame"])
    pre_hit_floor_changes = []
    if experimental_pre_hit_floor and sport == "padel" and players_file.exists():
        from courtlens.pipeline.bounce_hit_sequence import recover_pre_hit_floors
        additions, pre_hit_floor_changes = recover_pre_hit_floors(
            events, track, pframes, stride, mapper, spec)
        events = sorted(events + additions, key=lambda e: e["frame"])
    stable_hit_changes = []
    if experimental_stable_hit_timing and sport == "padel" and players_file.exists():
        from courtlens.pipeline.hit_timing import refine_hits_after_floor
        stable_hit_changes = refine_hits_after_floor(events, track, pframes, stride, mapper)
    departure_hit_changes = []
    departure_wall_changes = []
    if experimental_departure_contacts and sport == "padel" and players_file.exists():
        from courtlens.pipeline.departure_contacts import refine_departure_contacts
        events, departure_hit_changes, departure_wall_changes = refine_departure_contacts(
            events, track, pframes, stride, mapper)
    side_wall_changes = []
    if experimental_side_wall_typing and sport == "padel" and players_file.exists() and pose is not None:
        from courtlens.pipeline.wall_contacts import retype_side_wall_hits
        side_wall_changes = retype_side_wall_hits(events, track, pframes, res, spec, stride)
    wall_floor_changes = []
    if experimental_wall_floor_sequence and sport == "padel" and players_file.exists() and pose is not None:
        from courtlens.pipeline.wall_floor_sequence import retype_wall_floor_sequences
        wall_floor_changes = retype_wall_floor_sequences(events, track, pframes, res, spec, stride, mapper)
    low_volley_changes = []
    if experimental_low_volleys and sport == "padel" and players_file.exists():
        from courtlens.pipeline.low_volleys import retype_low_volleys
        low_volley_changes = retype_low_volleys(events, track, pframes, stride, spec.length/2)
    corroborated_floor_changes = []
    if experimental_corroborated_floors and sport == "padel" and players_file.exists() and raw_file.exists():
        from courtlens.pipeline.corroborated_floor import retype_corroborated_floors
        corroborated_floor_changes = retype_corroborated_floors(
            events, track, json.loads(raw_file.read_text()).get('candidates'), pframes, stride, mapper, spec)
    launch_apex_changes = []
    if experimental_launch_apexes and sport == "padel" and players_file.exists():
        from courtlens.pipeline.launch_apex import filter_launch_apexes
        events, launch_apex_changes = filter_launch_apexes(events, track, pframes, stride)
    release_apex_changes = []
    if experimental_release_apexes and sport == "padel" and players_file.exists():
        from courtlens.pipeline.release_apex import filter_release_apexes
        events, release_apex_changes = filter_release_apexes(events, track, pframes, stride)
    floor_apex_changes = []
    if experimental_floor_apexes and sport == "padel" and pose is not None:
        from courtlens.pipeline.floor_apex import filter_floor_apexes
        events, floor_apex_changes = filter_floor_apexes(events, track, res, spec)
    service_apex_changes = []
    if experimental_service_apexes and sport == 'padel' and pose is not None and players_file.exists():
        from courtlens.pipeline.service_apex import filter_service_apexes
        events, service_apex_changes = filter_service_apexes(events, track,
            json.loads(raw_file.read_text()).get('candidates') if raw_file.exists() else None,
            pframes, stride, res, spec, boundary_hit_changes)
    on_progress(0.7)

    receiver_return_changes = []
    if experimental_receiver_returns and sport == 'padel' and players_file.exists() and raw_file.exists():
        from courtlens.pipeline.receiver_return_contacts import refine_receiver_returns
        with session() as s:
            protected = [ev.frame for ev in s.exec(select(Event).where(
                Event.clip_id == clip_id, Event.source != 'auto'))]
        events, receiver_return_changes = refine_receiver_returns(events, track,
            json.loads(raw_file.read_text()).get('candidates'), pframes, stride,
            spec, boundary_hit_changes, protected)

    # Learned player-context veto of balls held, handled or mistaken near a
    # player (offline-validated on unseen venues; see the unseen-venue benchmark notes).
    context_filtered = []
    if experimental_player_context_filter and sport == 'padel' and players_file.exists():
        from courtlens.pipeline.player_context_filter import filter_events, load_filter
        context_model = load_filter()
        if context_model is not None:
            events, context_filtered = filter_events(events, track, pframes, stride, context_model)

    # Hit proposals from player swings (stored poses; off unless enabled).
    swing_hits = []
    swing_series = None
    from courtlens.pipeline import event_postprocess
    from courtlens.pipeline import swing_hits as swing_hits_mod
    if sport == "padel" and players_file.exists() and (swing_hits_mod.ENABLED or event_postprocess.RETYPE_ENABLED):
        swing_series = swing_hits_mod.compute_series(track, json.loads(players_file.read_text()))
    if swing_hits_mod.ENABLED and swing_series is not None:
        swing_hits = swing_hits_mod.propose(events, track, {}, mapper, series=swing_series)
        events = sorted(events + swing_hits, key=lambda ev: ev["frame"])

    # Inter-segment quadratic ray-intersection hit proposals (both padel & tennis).
    junction_hits = []
    if JUNCTION_HITS_ENABLED:
        junction_hits = propose_segment_junctions(track, events, mapper)
        if junction_hits:
            if players_file.exists():
                attribute_hits(junction_hits, pts, pframes, stride, get_spec(sport).length / 2)
            events = sorted(events + junction_hits, key=lambda ev: ev["frame"])

    # Floor-bounce vertical kinematics & calibrated ground-plane bounds.
    floor_geometry_changes = []
    if FLOOR_GEOMETRY_ENABLED:
        events, floor_geometry_changes = enforce_floor_geometry(
            events, track, mapper, get_spec(sport), sport
        )
        if players_file.exists() and any(c["action"] == "retyped_to_hit" for c in floor_geometry_changes):
            attribute_hits(events, pts, pframes, stride, get_spec(sport).length / 2)

    # Tennis post-cleanup: smooth-arc veto, distractor jitter suppression, hit NMS.
    tennis_cleanup = []
    if sport == "tennis" and TENNIS_CLEANUP_ENABLED:
        events, tennis_cleanup = clean_tennis_events(
            events, track, protected_frames={e["frame"] for e in junction_hits}
        )

    # Live-play gate (detect_play_state; padel on GPU): auto events in predicted
    # dead play are dropped. Unseen-venue test: P 0.181 -> 0.338, R 0.588 -> 0.515
    # (the unseen-venue benchmark notes 2026-11-28). No play_state.json -> no-op.
    from courtlens.pipeline.live_play import gate_events
    from courtlens.pipeline.live_play import load as load_play_state
    play_state = load_play_state(cdir)
    events, dead_play_events = gate_events(events, cdir)

    # Player-context filter refitted on gated events (held balls, pre-serve
    # bounces, duplicates and smooth-arc artifacts). Only behind a gate that
    # ran: its threshold was chosen on gated events.
    post_gate_filtered = []
    if sport == "padel" and players_file.exists():
        from courtlens.pipeline.player_context_filter import post_gate_filter
        events, post_gate_filtered = post_gate_filter(
            events, track, pframes, stride,
            gate_ran=play_state is not None,
            mapper=mapper, spec=get_spec(sport),
            play_state=play_state, swing_series=swing_series,
        )

    # Duplicate-hit NMS, then swing-based bounce -> hit retype (padel; train-only choices,
    # see event_postprocess).
    hit_nms_dropped, swing_retyped = [], []
    if sport == "padel":
        if event_postprocess.HIT_NMS_ENABLED:
            events, hit_nms_dropped = event_postprocess.hit_nms(events, track["fps"])
        if event_postprocess.RETYPE_ENABLED:
            events, swing_retyped = event_postprocess.retype_bounces(events, swing_series, track["fps"])

    with session() as s:
        reviewed = [
            ev.frame for ev in s.exec(
                select(Event).where(
                    Event.clip_id == clip_id, Event.source != "auto"
                )
            )
        ]
        for old in s.exec(
            select(Event).where(Event.clip_id == clip_id, Event.source == "auto")
        ):
            s.delete(old)
        kept = suppress_reviewed(events, reviewed)
        for ev in kept:
            s.add(Event(clip_id=clip_id, source="auto", **ev))
        s.commit()
    if len(kept) != len(events):
        print(f"[detect_events] {clip_id}: {len(events) - len(kept)} auto "
              f"events suppressed by {len(reviewed)} reviewed frames")
    events = kept
    kept_frames = {ev["frame"] for ev in kept if ev["type"] == "hit"}
    retimed_frames = {c["previous_frame"]: c["frame"] for c in timing_changes}
    for change in stable_hit_changes + departure_hit_changes:
        old, new = change["previous_frame"], change["frame"]
        retimed_frames = {key: new if value == old else value for key, value in retimed_frames.items()}
        retimed_frames[old] = new
    floor_retimed_frames = {c['previous_frame']:c['frame'] for c in late_floor_changes}
    # Keep service boundaries attached to their event if timing moved it.
    for contact in service_context + retyped + racket_launches:
        contact["frame"] = retimed_frames.get(contact["frame"], contact["frame"])
    if sport == 'padel' and players_file.exists():
        from courtlens.pipeline.service_sequence import service_sequences
        established = {c['frame'] for c in service_context}
        service_context.extend(c for c in service_sequences(
            kept, track, pframes, stride, spec.length/2, spec.serve_min_from_net)
            if c['frame'] not in established)
        if experimental_service_boundary_hits and raw_file.exists():
            from courtlens.pipeline.boundary_service_context import boundary_services
            established = {c['frame'] for c in service_context}
            service_context.extend(c for c in boundary_services(
                kept, track, json.loads(raw_file.read_text()).get('candidates'),
                pframes, stride, boundary_hit_changes, spec.length/2, spec.serve_min_from_net)
                if c['frame'] not in established)
    (cdir / "event_context.json").write_text(json.dumps({
        **({'experimental_service_boundary_speeds': True}
           if experimental_service_boundary_speeds else {}),
        **({'handling_departures': handling_departures} if experimental_handling_departures else {}),
        **({'service_departures': service_departures} if experimental_service_departures else {}),
        **({'low_volleys': low_volley_changes} if experimental_low_volleys else {}),
        **({'corroborated_floors': corroborated_floor_changes} if experimental_corroborated_floors else {}),
        **({'launch_apexes': launch_apex_changes} if experimental_launch_apexes else {}),
        **({'racket_wall_conflicts': racket_wall_changes} if experimental_racket_wall_conflicts else {}),
        **({'release_apexes': release_apex_changes} if experimental_release_apexes else {}),
        **({'floor_apexes': floor_apex_changes} if experimental_floor_apexes else {}),
        **({'service_apexes': service_apex_changes} if experimental_service_apexes else {}),
        **({'receiver_returns': receiver_return_changes} if experimental_receiver_returns else {}),
        **({'player_context_filter': context_filtered} if experimental_player_context_filter else {}),
        **({'boundary_hits': boundary_hit_changes}
           if experimental_boundary_hits or experimental_service_boundary_hits else {}),
        "service_launches": [c for c in service_context if c["frame"] in kept_frames],
        "unused_wall_kinks": unused_wall_kinks,
        "dead_play_events": dead_play_events,
        "post_gate_context_filtered": post_gate_filtered,
        "swing_hits": [ev["frame"] for ev in swing_hits],
        "junction_hits": [ev["frame"] for ev in junction_hits],
        "floor_geometry": floor_geometry_changes,
        "tennis_cleanup": tennis_cleanup,
        "hit_nms_dropped": [ev["frame"] for ev in hit_nms_dropped],
        "swing_retyped": swing_retyped,
        "recovered_racket_launches": [c for c in racket_launches if c['frame'] in kept_frames],
        "retyped_contacts": retyped,
        "floor_retyped_contacts": floor_retyped,
        "recovered_floor_contacts": [c for c in recovered_floors if any(
            e['frame'] == c['frame'] and e['type'] == 'floor_bounce' for e in kept)],
        "timing_changes": timing_changes,
        "late_floor_timing": late_floor_changes,
        "overhead_gaps": overhead_gap_changes,
        "perspective_floors": perspective_floor_changes,
        "pre_hit_floors": pre_hit_floor_changes,
        "stable_hit_timing": stable_hit_changes,
        "departure_hit_timing": departure_hit_changes,
        "departure_wall_continuity": departure_wall_changes,
        "side_wall_typing": side_wall_changes,
        "wall_floor_sequence": wall_floor_changes,
        "wrist_holds": wrist_holds,
        "unreachable_hits": unreachable_hits,
        "hit_evidence": hit_evidence,
        "smooth_wall_apexes": smooth_walls,
        "suppressed_candidates": [e for e in before_context if not any(
            k["frame"] == (retimed_frames.get(e["frame"], e["frame"])
                           if e["type"] == "hit" else floor_retimed_frames.get(e['frame'], e['frame'])
                           if e['type'] == 'floor_bounce' else e['frame'])
            and k["type"] == e["type"] for k in kept)],
    }))

    n_shots = compute_shots(clip_id)
    on_progress(1.0)
    print(f"[detect_events] {clip_id}: {len(events)} events, {n_shots} shots")
    return {}
