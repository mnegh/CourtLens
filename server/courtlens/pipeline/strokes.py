"""classify_strokes stage: pose at contact -> stroke type per shot.

For each hit with an attributed player, crop that player's box (from the
detect_players artifact, nearest sampled frame) at the hit frame ±1, run
KeypointRCNN on the crops, extract normalized pose features, and classify
with the LightGBM trained on THETIS + the Roboflow tennis-pose dataset
(forehand / backhand / volley / serve / ready_position). ready_position is
a rejection class — it means the crop shows no stroke, and maps to
stroke=unknown. Serve shots detected by rally position keep their kinematic
is_serve flag; the pose classifier's own "serve" prediction is corroborating.
"""

import json
from typing import Callable

import cv2
import numpy as np
from sqlmodel import select

from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.db import session
from courtlens.db.models import Shot
from courtlens.models_ml.stroke_features import STROKE_CLASSES, pose_features

MODEL_PATH = WEIGHTS_DIR / "stroke_lgbm.txt"
CROP_MARGIN = 0.35  # fraction of box size added around the player crop
MIN_PROB = 0.45
# below this box height there isn't enough pixel signal for any pose model
# (ViTPose+ small holds PCK 0.975 down to 45px — see eval_pose_small.py —
# which unlocked tennis far players; KeypointRCNN needed 80)
MIN_BOX_H = 40


def _crop(frame: np.ndarray, box: list) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mx, my = w * CROP_MARGIN, h * CROP_MARGIN
    x1, x2 = int(max(x1 - mx, 0)), int(min(x2 + mx, frame.shape[1]))
    y1, y2 = int(max(y1 - my, 0)), int(min(y2 + my, frame.shape[0]))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return frame[y1:y2, x1:x2]


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    players_file = cdir / "players.json"
    if not MODEL_PATH.exists() or not players_file.exists():
        print(f"[classify_strokes] {clip_id}: model or players artifact missing, skipping")
        on_progress(1.0)
        return {}

    import lightgbm as lgb

    from courtlens.models_ml.pose import PoseEstimator

    booster = lgb.Booster(model_file=str(MODEL_PATH))
    pdata = json.loads(players_file.read_text())
    pframes = {int(k): v for k, v in pdata["frames"].items()}
    stride = pdata.get("stride", 3)

    with session() as s:
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
    track = json.loads((cdir / "track.json").read_text())
    points = track["points"]

    # one sequential decode pass gathering hit_frame±1 for every shot
    # (CAP_PROP_POS_FRAMES seeking is frame-inaccurate on H.264)
    wanted: set[int] = set()
    for shot in shots:
        wanted.update(
            f for f in (shot.hit_frame - 1, shot.hit_frame, shot.hit_frame + 1)
            if f >= 0
        )
    hit_frames: dict[int, np.ndarray] = {}
    if wanted:
        cap = cv2.VideoCapture(str(cdir / "video.mp4"))
        last = max(wanted)
        idx = 0
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                hit_frames[idx] = frame
            idx += 1
        cap.release()

    pose = PoseEstimator()
    updated = 0
    for i, shot in enumerate(shots):
        # the hitter's box: nearest sampled frame, person closest to the ball
        cand_frames = [
            f for f in range(shot.hit_frame - stride, shot.hit_frame + stride + 1)
            if f in pframes and pframes[f]
        ]
        ball = points[shot.hit_frame] if shot.hit_frame < len(points) else None
        box = None
        if cand_frames and ball is not None:
            best_d = 1e9
            for f in cand_frames:
                for p in pframes[f]:
                    bx = p["box"]
                    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                    d = float(np.hypot(cx - ball[0], cy - ball[1]))
                    if d < best_d:
                        best_d, box = d, bx
        if box is None or box[3] - box[1] < MIN_BOX_H:
            shot.stroke = "unknown"
            continue

        crops = []
        for f in (shot.hit_frame - 1, shot.hit_frame, shot.hit_frame + 1):
            frame = hit_frames.get(max(f, 0))
            if frame is not None:
                c = _crop(frame, box)
                if c is not None:
                    crops.append(c)
        feats = [
            ft for ft in (pose_features(k) for k in pose.estimate(crops))
            if ft is not None
        ] if crops else []
        if not feats:
            shot.stroke = "unknown"
            continue
        probs = booster.predict(np.array(feats)).mean(axis=0)
        best = int(np.argmax(probs))
        label = STROKE_CLASSES[best]
        if probs[best] >= MIN_PROB and label != "ready_position":
            shot.stroke = label
            shot.stroke_confidence = round(float(probs[best]), 3)
            updated += 1
        else:
            # ready_position = the crop shows no stroke (wrong player or
            # between shots) -> honest unknown rather than a guess
            shot.stroke = "unknown"
            shot.stroke_confidence = None
        on_progress(0.1 + 0.9 * (i + 1) / max(len(shots), 1))

    with session() as s:
        for shot in shots:
            s.merge(shot)
        s.commit()
    on_progress(1.0)
    print(f"[classify_strokes] {clip_id}: {updated}/{len(shots)} classified")
    return {}
