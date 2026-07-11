"""detect_players stage: person detection -> court positions -> side stats.

Samples every STRIDE-th frame, detects persons, maps feet to court
coordinates, keeps those on/near the court (sport-aware margins + horizon
check), runs pose on each kept player crop, and aggregates per-side movement
stats. Artifact: <clip_dir>/players.json
  {"stride": N, "frames": {frame: [{feet_court: [x, y], box, conf,
                                    kps: [[u, v, score] x17]?}, ...]},
   "stats": {"near": {...}, "far": {...}}}

Side = court half by y (near < net_y). Distance covered uses greedy
frame-to-frame matching of detections within each side (handles up to two
players per side, i.e. padel doubles and tennis singles alike).
"""

import json
from typing import Callable

import cv2
import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.db import session
from courtlens.db.models import Calibration

STRIDE = 3  # detect every 3rd frame
BATCH = 8
# meters beyond the lines still counted as a player position: (sides, ends).
# Padel back walls are solid glass (nobody stands behind them on the ground
# plane) but side door exits allow out-of-court play; tennis returners stand
# deep behind the baseline.
COURT_MARGINS = {"padel": (2.0, 0.5), "tennis": (3.0, 4.0)}
DEFAULT_MARGIN = (2.5, 2.5)
MAX_STEP_M = 2.5  # per-sample matching gate for distance accumulation
POSE_CROP_MARGIN = 0.35  # fraction of box size added around the player crop
# a lunging player compresses to ~0.6-0.75 of standing height; seated or
# glass-occluded spectators measure ~0.45 (see PROGRESS 2026-07-11)
MIN_HEIGHT_RATIO = 0.55

_detector = None
_pose = None


def _get_detector():
    global _detector
    if _detector is None:
        from courtlens.models_ml.person_detect import PersonDetector

        _detector = PersonDetector()
    return _detector


def _get_pose():
    global _pose
    if _pose is None:
        from courtlens.models_ml.pose import PoseEstimator

        _pose = PoseEstimator()
    return _pose


def _pose_crop(frame: np.ndarray, box: list) -> tuple | None:
    x1, y1, x2, y2 = box
    mx = (x2 - x1) * POSE_CROP_MARGIN
    my = (y2 - y1) * POSE_CROP_MARGIN
    x1 = int(max(x1 - mx, 0))
    y1 = int(max(y1 - my, 0))
    x2 = int(min(x2 + mx, frame.shape[1]))
    y2 = int(min(y2 + my, frame.shape[0]))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return frame[y1:y2, x1:x2], (x1, y1)


def _side_stats(
    frames: dict, net_y: float, fps: float, stride: int
) -> dict:
    """Per-side distance covered + mean position via greedy matching."""
    sides = {"near": [], "far": []}  # list of (frame, [positions])
    for f, persons in sorted(frames.items()):
        by_side = {"near": [], "far": []}
        for p in persons:
            side = "near" if p["feet_court"][1] < net_y else "far"
            by_side[side].append(p["feet_court"])
        for side in sides:
            sides[side].append((f, by_side[side]))

    stats = {}
    for side, seq in sides.items():
        dist = 0.0
        positions = []
        prev: list = []
        for _f, cur in seq:
            positions.extend(cur)
            if prev and cur:
                used = set()
                for p in cur:
                    best, best_d = None, MAX_STEP_M
                    for j, q in enumerate(prev):
                        if j in used:
                            continue
                        d = float(np.hypot(p[0] - q[0], p[1] - q[1]))
                        if d < best_d:
                            best, best_d = j, d
                    if best is not None:
                        used.add(best)
                        dist += best_d
            prev = cur
        pos = np.array(positions) if positions else np.zeros((0, 2))
        stats[side] = {
            "distance_m": round(dist, 1),
            "samples": len(positions),
            "mean_x": round(float(pos[:, 0].mean()), 2) if len(pos) else None,
            "mean_y": round(float(pos[:, 1].mean()), 2) if len(pos) else None,
        }
    return stats


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    if cal is None:
        print(f"[detect_players] {clip_id}: no calibration, skipping")
        on_progress(1.0)
        return {}
    mapper = CourtMapper(json.loads(cal.result_json))
    spec = get_spec(cal.sport)

    cap = cv2.VideoCapture(str(cdir / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    detector = _get_detector()
    pose = _get_pose()
    mx, my = COURT_MARGINS.get(cal.sport, DEFAULT_MARGIN)

    frames: dict[int, list] = {}
    batch_frames, batch_ids = [], []

    def flush():
        nonlocal batch_frames, batch_ids
        if not batch_frames:
            return
        batch_kept = []  # (frame image, kept persons) per batch frame
        for img, fid, persons in zip(
            batch_frames, batch_ids, detector.detect(batch_frames)
        ):
            kept = []
            for p in persons:
                feet = np.array([p["feet"]])
                if not bool(mapper.on_ground(feet)[0]):
                    continue  # beyond-horizon mirage (stands, spectators)
                c = mapper.to_court(feet)
                x, y = float(c[0, 0]), float(c[0, 1])
                if not (-mx <= x <= spec.width + mx
                        and -my <= y <= spec.length + my):
                    continue
                # apparent height must roughly match the claimed position:
                # seated/occluded spectators (feet hidden by glass frames or
                # benches) have box bottoms that project on-court but boxes
                # far too short for a standing player there
                eh = mapper.expected_pixel_height((x, y))
                if eh and (p["box"][3] - p["box"][1]) < MIN_HEIGHT_RATIO * eh:
                    continue
                kept.append({"feet_court": [round(x, 2), round(y, 2)],
                             "box": p["box"],
                             "conf": p["conf"]})
            frames[fid] = kept
            batch_kept.append((img, kept))
        # pose for every kept player, one batched call across the flush
        crops, refs = [], []  # refs: (person dict, crop offset)
        for img, kept in batch_kept:
            for p in kept:
                c = _pose_crop(img, p["box"])
                if c is not None:
                    crops.append(c[0])
                    refs.append((p, c[1]))
        if crops:
            for kps, (p, (ox, oy)) in zip(pose.estimate(crops), refs):
                if kps is not None:
                    kps = kps.copy()
                    kps[:, 0] += ox
                    kps[:, 1] += oy
                    p["kps"] = [[round(float(u), 1), round(float(v), 1),
                                 round(float(s), 2)] for u, v, s in kps]
        batch_frames, batch_ids = [], []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % STRIDE == 0:
            batch_frames.append(frame)
            batch_ids.append(idx)
            if len(batch_frames) >= BATCH:
                flush()
                on_progress(min(idx / total, 0.95))
        idx += 1
    flush()
    cap.release()

    stats = _side_stats(frames, spec.length / 2, fps, STRIDE)
    artifact = {"stride": STRIDE, "fps": fps,
                "frames": {str(k): v for k, v in frames.items()},
                "stats": stats}
    (cdir / "players.json").write_text(json.dumps(artifact))

    from courtlens.effects.heatmap import render_heatmap

    heat = render_heatmap(artifact, spec.lines, spec.width, spec.length)
    if heat is not None:
        cv2.imwrite(str(cdir / "heatmap.png"), heat)
    on_progress(1.0)
    print(f"[detect_players] {clip_id}: {sum(len(v) for v in frames.values())} "
          f"detections, near {stats['near']['distance_m']}m / "
          f"far {stats['far']['distance_m']}m")
    return {}
