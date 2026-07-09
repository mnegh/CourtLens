"""detect_players stage: person detection -> court positions -> side stats.

Samples every STRIDE-th frame, detects persons, maps feet to court
coordinates, keeps those on/near the court, and aggregates per-side movement
stats. Artifact: <clip_dir>/players.json
  {"stride": N, "frames": {frame: [{feet_court: [x, y], conf}, ...]},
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
COURT_MARGIN = 2.5  # meters beyond lines still counts as a player position
MAX_STEP_M = 2.5  # per-sample matching gate for distance accumulation

_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from courtlens.models_ml.person_detect import PersonDetector

        _detector = PersonDetector()
    return _detector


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

    frames: dict[int, list] = {}
    batch_frames, batch_ids = [], []

    def flush():
        nonlocal batch_frames, batch_ids
        if not batch_frames:
            return
        for fid, persons in zip(batch_ids, detector.detect(batch_frames)):
            kept = []
            for p in persons:
                c = mapper.to_court(np.array([p["feet"]]))
                x, y = float(c[0, 0]), float(c[0, 1])
                if (-COURT_MARGIN <= x <= spec.width + COURT_MARGIN
                        and -COURT_MARGIN <= y <= spec.length + COURT_MARGIN):
                    kept.append({"feet_court": [round(x, 2), round(y, 2)],
                                 "box": p["box"],
                                 "conf": p["conf"]})
            frames[fid] = kept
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
    (cdir / "players.json").write_text(
        json.dumps({"stride": STRIDE, "fps": fps,
                    "frames": {str(k): v for k, v in frames.items()},
                    "stats": stats})
    )
    on_progress(1.0)
    print(f"[detect_players] {clip_id}: {sum(len(v) for v in frames.values())} "
          f"detections, near {stats['near']['distance_m']}m / "
          f"far {stats['far']['distance_m']}m")
    return {}
