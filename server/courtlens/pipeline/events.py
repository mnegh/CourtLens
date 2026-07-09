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

V_SMOOTH = 2  # frames each side for velocity averaging
MIN_VY_MS = 1.2  # m/s: minimum fall/rise speed for a floor bounce
MIN_REV_MS = 1.5  # m/s: minimum approach/depart speed for reversals
WALL_MARGIN_M = 0.9  # court-coord distance from a wall to call it a wall bounce
SPEED_JUMP_RATIO = 1.6  # |v| jump that suggests a hit even without reversal
MERGE_WINDOW = 4  # frames: candidates closer than this are merged
AUDIO_WINDOW = 3  # frames: audio onset within this of a hit boosts confidence


def _velocities(coords: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame smoothed velocity (units of coords per second)."""
    n = len(coords)
    v = np.zeros_like(coords)
    for i in range(n):
        a, b = max(0, i - V_SMOOTH), min(n - 1, i + V_SMOOTH)
        if b > a:
            v[i] = (coords[b] - coords[a]) / ((b - a) / fps)
    return v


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
) -> bool:
    """Does the camera ray through image point uv intersect a wall quad?

    A ball in contact with the glass lies ON a known 3D plane, so the ray-plane
    intersection recovers its true position there — immune to the ground-plane
    parallax that corrupts apparent court positions of airborne balls.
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
        return True
    return False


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

    for s, e in segments:
        idx = [f for f in range(s, e + 1) if points[f] is not None]
        if len(idx) < 2 * V_SMOOTH + 3:
            continue
        px = np.array([points[f] for f in idx], dtype=np.float64)

        court = None
        if mapper is not None:
            court = mapper.to_court(px)
            v_court = _velocities(court, fps)
            speed = np.linalg.norm(v_court, axis=1)
        v_img = _velocities(px, fps)
        speed_img = np.linalg.norm(v_img, axis=1)

        for i in range(V_SMOOTH + 1, len(idx) - V_SMOOTH - 1):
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

            # 1. Wall bounce: kink whose image point lies on a wall quad (3D test)
            if is_kink and pose is not None and ray_hits_wall(px[i], *pose, spec=spec):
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
    for ev in events:
        if merged and ev["frame"] - merged[-1]["frame"] < MERGE_WINDOW:
            prev = merged[-1]
            if (ev["confidence"], rank[ev["type"]]) > (prev["confidence"], rank[prev["type"]]):
                merged[-1] = ev
        else:
            merged.append(ev)
    return merged


def fuse_audio(events: list[dict], onset_frames: list[int]) -> None:
    """Boost confidence of events with a nearby audio transient, in place."""
    if not onset_frames:
        return
    onsets = np.array(onset_frames)
    for ev in events:
        near = np.min(np.abs(onsets - ev["frame"])) if len(onsets) else 999
        if near <= AUDIO_WINDOW:
            boost = 0.3 if ev["type"] == "hit" else 0.15
            ev["confidence"] = min(1.0, ev["confidence"] + boost)


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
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

    # Learned classifier (trained on TrackNet tennis events) takes over
    # hit/floor typing when its model exists; the pose-based wall test stays
    # geometric (the classifier has no wall class). Kinematic candidates
    # remain the fallback.
    from courtlens.models_ml.event_classifier import EventClassifier

    if EventClassifier.available():
        learned = EventClassifier().scan(pts, track["segments"], track["width"])
        walls = [ev for ev in kinematic if ev["type"] == "wall_bounce"]
        merged: list[dict] = list(walls)
        for ev in learned:
            near_wall = any(abs(ev["frame"] - w["frame"]) <= 3 for w in walls)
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
    on_progress(0.5)
    fuse_audio(events, audio_onset_frames(cdir / "audio.wav", track["fps"]))

    # Hit attribution: side of the nearest detected player (when the
    # detect_players artifact exists). Resolves per-side stats and helps the
    # hit-vs-bounce ambiguity downstream.
    players_file = cdir / "players.json"
    if players_file.exists():
        pdata = json.loads(players_file.read_text())
        pframes = {int(k): v for k, v in pdata["frames"].items()}
        stride = pdata.get("stride", 3)
        for ev in events:
            if ev["type"] != "hit" or ev.get("court_x") is None:
                continue
            nearby = [
                pframes[f]
                for f in range(ev["frame"] - 2 * stride, ev["frame"] + 2 * stride + 1)
                if f in pframes and pframes[f]
            ]
            best, best_d = None, 6.0  # meters gate
            for persons in nearby:
                for p in persons:
                    d = float(
                        np.hypot(
                            p["feet_court"][0] - ev["court_x"],
                            p["feet_court"][1] - ev["court_y"],
                        )
                    )
                    if d < best_d:
                        best, best_d = p, d
            if best is not None:
                net_y = get_spec(sport).length / 2
                ev["player"] = "near" if best["feet_court"][1] < net_y else "far"
    on_progress(0.7)

    with session() as s:
        for old in s.exec(
            select(Event).where(Event.clip_id == clip_id, Event.source == "auto")
        ):
            s.delete(old)
        for ev in events:
            s.add(Event(clip_id=clip_id, source="auto", **ev))
        s.commit()

    n_shots = compute_shots(clip_id)
    on_progress(1.0)
    print(f"[detect_events] {clip_id}: {len(events)} events, {n_shots} shots")
    return {}
