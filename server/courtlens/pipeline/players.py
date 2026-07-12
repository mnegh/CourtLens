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
# phantom filter: spectators at the glass and detector flicker survive the
# geometric gates, but they don't behave like players over time — real
# players persist for many samples AND keep moving
MAX_GAP_SAMPLES = 15  # ~1.5 s at stride 3 / 30 fps before a track retires
MIN_TRACK_SECONDS = 1.5  # shorter tracks are flicker
MIN_TRACK_SPREAD_M = 0.30  # RMS wander; standing spectators sway less
MAX_SIDE_PLAYERS = 2  # padel doubles and tennis singles alike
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


def _build_tracks(frames: dict) -> list[dict]:
    """Greedy nearest-neighbour linking of detections across samples.

    Returns tracks as {"obs": [(frame, det_index, (x, y)), ...]}; every
    detection lands in exactly one track (unmatched ones start their own).
    """
    tracks: list[dict] = []  # obs + ("last": (frame, (x, y)))
    for f, persons in sorted(frames.items()):
        cands = []
        for ti, t in enumerate(tracks):
            lf, (lx, ly) = t["last"]
            gap = f - lf
            if gap > MAX_GAP_SAMPLES * STRIDE:
                continue  # retired
            gate = min(MAX_STEP_M * max(1.0, gap / STRIDE), 4.0)
            for pi, p in enumerate(persons):
                x, y = p["feet_court"]
                d = float(np.hypot(x - lx, y - ly))
                if d <= gate:
                    cands.append((d, ti, pi))
        cands.sort()
        used_t: set[int] = set()
        used_p: set[int] = set()
        for d, ti, pi in cands:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            x, y = frames[f][pi]["feet_court"]
            tracks[ti]["obs"].append((f, pi, (x, y)))
            tracks[ti]["last"] = (f, (x, y))
        for pi, p in enumerate(persons):
            if pi not in used_p:
                x, y = p["feet_court"]
                tracks.append({"obs": [(f, pi, (x, y))], "last": (f, (x, y))})
    return tracks


def _filter_phantoms(
    frames: dict, net_y: float, fps: float, stride: int
) -> dict:
    """Keep only detections belonging to player-like tracks.

    A track is player-like when it persists >= MIN_TRACK_SECONDS and wanders
    >= MIN_TRACK_SPREAD_M RMS from its mean. Frames are then capped at
    MAX_SIDE_PLAYERS per court half, preferring the longest tracks (real
    players fragment into long tracks; leaked spectators rarely outrank them).
    """
    tracks = _build_tracks(frames)
    min_samples = max(3, int(MIN_TRACK_SECONDS * fps / stride))
    det_track: dict[tuple, dict] = {}  # (frame, det_index) -> track
    for t in tracks:
        pos = np.array([xy for _, _, xy in t["obs"]])
        t["n"] = len(pos)
        t["spread"] = float(
            np.sqrt(((pos - pos.mean(axis=0)) ** 2).sum(axis=1).mean())
        )
        t["ok"] = t["n"] >= min_samples and t["spread"] >= MIN_TRACK_SPREAD_M
        for f, pi, _xy in t["obs"]:
            det_track[(f, pi)] = t

    out: dict[int, list] = {}
    for f, persons in frames.items():
        kept = [
            (det_track[(f, pi)], p)
            for pi, p in enumerate(persons)
            if det_track[(f, pi)]["ok"]
        ]
        by_side: dict[str, list] = {"near": [], "far": []}
        for t, p in kept:
            side = "near" if p["feet_court"][1] < net_y else "far"
            by_side[side].append((t, p))
        result = []
        for side_dets in by_side.values():
            side_dets.sort(key=lambda tp: -tp[0]["n"])
            result.extend(p for _t, p in side_dets[:MAX_SIDE_PLAYERS])
        out[f] = result
    return out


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

    raw_dets = sum(len(v) for v in frames.values())
    frames = _filter_phantoms(frames, spec.length / 2, fps, STRIDE)
    kept_dets = sum(len(v) for v in frames.values())
    if raw_dets:
        print(
            f"[detect_players] {clip_id}: phantom filter kept "
            f"{kept_dets}/{raw_dets} detections"
        )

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
