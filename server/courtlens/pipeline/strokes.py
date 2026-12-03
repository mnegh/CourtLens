"""classify_strokes stage: pose at contact -> stroke type per shot.

For each hit with an attributed player, crop that player's box (from the
detect_players artifact, nearest sampled frame) around the hit frame, run
pose estimation on the crops, extract normalized pose features, and
classify with a sport-specific LightGBM:

  - tennis (default): stroke_lgbm.txt, trained on THETIS + Roboflow tennis
    pose (forehand / backhand / volley / serve / ready_position); one
    static-pose row per crop at hit±1, probabilities averaged.
  - padel: stroke_lgbm_padel.txt, trained on PadelTracker100 (forehand /
    backhand / smash / ready_position — no volley class in the source, and
    the underhand padel serve is kinematically a forehand). Temporal rows
    (static pose + swing-direction deltas across ±1 and ±2 frames, plus a
    ball-relative block from the smoothed track — see ball_features) are
    scored at several offsets around the hit frame and the most confident
    stroke verdict wins: the model is trained tightly around contact, and
    detected hit frames sit 4-6 frames off true contact often enough that
    scoring only the hit frame reads as ready_position.

ready_position is a rejection class — it means the crop shows no stroke,
and maps to stroke=unknown. Serve shots detected by rally position keep
their kinematic is_serve flag regardless of sport.
"""

import json
from typing import Callable

import cv2
import numpy as np
from sqlmodel import select

from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.db import session
from courtlens.db.models import Calibration, Shot
from courtlens.models_ml.stroke_features import (
    BALL_SPAN,
    DELTA_SPANS,
    PADEL_STROKE_CLASSES,
    STROKE_CLASSES,
    ball_features,
    pose_features,
    temporal_features,
)

MODEL_PATHS = {
    "tennis": WEIGHTS_DIR / "stroke_lgbm.txt",
    "padel": WEIGHTS_DIR / "stroke_lgbm_padel.txt",
}
CLASSES = {"tennis": STROKE_CLASSES, "padel": PADEL_STROKE_CLASSES}
# overhead-subtype refinement (train_overheads.py): a confident padel
# "smash" is re-scored as bandeja / vibora / smash on the same feature
# rows. Below the gate the honest umbrella label "smash" stays — the
# bandeja boundary is solid (label AUC 0.89) but vibora is subtler.
OVERHEAD_MODEL = WEIGHTS_DIR / "overhead_lgbm_padel.txt"
OVERHEAD_CLASSES = ("bandeja", "vibora", "smash")
MIN_SUBTYPE_PROB = 0.55
CROP_MARGIN = 0.35  # fraction of box size added around the player crop
MIN_PROB = 0.45
# hit offsets searched (timing jitter). Measured 2026-07-17 (PROGRESS):
# even after refine_kink_frame, 12-18% of PT100 hits sit 5-8 frames from
# wrist contact (p95~6), and 26% of confident real-clip verdicts pick
# |offset|=6 — do NOT narrow this below +-6.
PADEL_CENTERS = (-6, -4, -2, 0, 2, 4, 6)
# PADEL_CENTERS / DELTA_SPANS / BALL_SPAN are FRAME offsets tuned on PT100
# footage; at higher fps the same frame counts span less real time, which
# both shrinks the searched window and feeds the model swing deltas smaller
# than anything it trained on. Scale all three by round(fps/REF_FPS) so a
# 50-60 fps clip searches the same ±0.2 s and computes deltas over the
# same real-time spans as training. (temporal deltas are raw displacement
# over the span, and ball velocity divides by a literal BALL_SPAN=2, i.e.
# px/frame-at-REF_FPS — so scaled spans reproduce training-scale values.)
REF_FPS = 30.0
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
    return frame[y1:y2, x1:x2], (x1, y1)


def _hitter_box(shot, points: list, pframes: dict[int, list], stride: int) -> list | None:
    """Select the hitter's bounding box around `shot.hit_frame`.

    Prefers the attributed `shot.player_id` (nearest sampled frame) so occluded
    or swing-proposed hits with `points[hit_frame] is None` are still classified
    and overlapping foreground players cannot steal the crop. Falls back to the
    person closest to the ball when no matching `pid` is available.
    """
    cand_frames = [
        f for f in range(shot.hit_frame - stride, shot.hit_frame + stride + 1)
        if f in pframes and pframes[f]
    ]
    if not cand_frames:
        return None
    if getattr(shot, "player_id", None):
        for f in sorted(cand_frames, key=lambda fr: abs(fr - shot.hit_frame)):
            for p in pframes[f]:
                if p.get("pid") == shot.player_id:
                    return p["box"]
    ball = points[shot.hit_frame] if 0 <= shot.hit_frame < len(points) else None
    if ball is None:
        return None
    best_d = 1e9
    box = None
    for f in cand_frames:
        for p in pframes[f]:
            bx = p["box"]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            d = float(np.hypot(cx - ball[0], cy - ball[1]))
            if d < best_d:
                best_d, box = d, bx
    return box


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    players_file = cdir / "players.json"

    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    sport = cal.sport if cal is not None and cal.sport in MODEL_PATHS else "tennis"
    model_path = MODEL_PATHS[sport]
    classes = CLASSES[sport]

    if not model_path.exists() or not players_file.exists():
        print(f"[classify_strokes] {clip_id}: model or players artifact missing, skipping")
        on_progress(1.0)
        return {}

    import lightgbm as lgb

    from courtlens.models_ml.pose import PoseEstimator

    booster = lgb.Booster(model_file=str(model_path))
    overhead = (
        lgb.Booster(model_file=str(OVERHEAD_MODEL))
        if sport == "padel" and OVERHEAD_MODEL.exists()
        else None
    )
    pdata = json.loads(players_file.read_text())
    pframes = {int(k): v for k, v in pdata["frames"].items()}
    stride = pdata.get("stride", 3)

    with session() as s:
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
    track = json.loads((cdir / "track.json").read_text())
    points = track["points"]

    # frame offsets scaled to the clip's frame rate (see REF_FPS note)
    fscale = max(1, round(float(track.get("fps") or REF_FPS) / REF_FPS))
    centers = tuple(c * fscale for c in PADEL_CENTERS)
    spans = tuple(sp * fscale for sp in DELTA_SPANS)
    ball_span = BALL_SPAN * fscale

    # the hitter's box per shot (players artifact + ball track only, no
    # pixels needed): nearest sampled frame, person closest to the ball
    reach = max(centers) + max(spans) if sport == "padel" else 1
    prepared = []  # (shot, box), sorted by hit frame for the streaming pass
    for shot in shots:
        box = _hitter_box(shot, points, pframes, stride)
        if box is None or box[3] - box[1] < MIN_BOX_H:
            shot.stroke = "unknown"
        else:
            prepared.append((shot, box))
    prepared.sort(key=lambda t: t[0].hit_frame)

    pose = PoseEstimator()
    updated = 0
    done = 0

    def classify(shot, box, crops_by_off, n_expected, origin):
        """Pose + features + model verdict for one shot (crops complete)."""
        nonlocal updated
        offsets = sorted(crops_by_off)
        # a failed crop anywhere in the window (degenerate box) -> unknown,
        # matching the old all-or-nothing behavior
        kps_by_off = (
            dict(zip(offsets, pose.estimate([crops_by_off[o] for o in offsets])))
            if offsets and len(offsets) == n_expected
            else {}
        )

        def ball_at(o):
            """Smoothed ball position at hit+o, shifted into crop coords."""
            f = shot.hit_frame + o
            if 0 <= f < len(points) and points[f] is not None:
                return np.array(points[f], dtype=np.float64) - origin
            return None
        if sport == "padel":
            # temporal rows at each searched offset; the most confident
            # stroke verdict anywhere in the window wins
            feats = []
            for c in centers:
                mid = kps_by_off.get(c)
                if mid is None:
                    continue
                ft = temporal_features(
                    mid,
                    [
                        (kps_by_off.get(c - s), kps_by_off.get(c + s))
                        for s in spans
                    ],
                )
                if ft is not None:
                    bf = ball_features(
                        mid,
                        ball_at(c - ball_span),
                        ball_at(c),
                        ball_at(c + ball_span),
                    )
                    feats.append(np.concatenate([ft, bf]))
            if not feats:
                shot.stroke = "unknown"
                return
            stroke_probs = booster.predict(np.array(feats))[
                :, : classes.index("ready_position")
            ]
            ri, ci = np.unravel_index(
                int(np.argmax(stroke_probs)), stroke_probs.shape
            )
            best_prob = float(stroke_probs[ri, ci])
            label = classes[int(ci)]
            confident = best_prob >= MIN_PROB
            if confident and label == "smash" and overhead is not None:
                sub = overhead.predict(np.array(feats)).mean(axis=0)
                si = int(np.argmax(sub))
                if float(sub[si]) >= MIN_SUBTYPE_PROB:
                    label = OVERHEAD_CLASSES[si]
        else:
            feats = [
                ft
                for ft in (pose_features(k) for k in kps_by_off.values())
                if ft is not None
            ]
            if not feats:
                shot.stroke = "unknown"
                return
            probs = booster.predict(np.array(feats)).mean(axis=0)
            best = int(np.argmax(probs))
            label = classes[best]
            best_prob = float(probs[best])
            confident = best_prob >= MIN_PROB and label != "ready_position"
        if confident:
            shot.stroke = label
            shot.stroke_confidence = round(best_prob, 3)
            updated += 1
        else:
            # low confidence / ready_position = the crops show no clear
            # stroke (wrong player, between shots, or off-domain pose)
            # -> honest unknown rather than a guess
            shot.stroke = "unknown"
            shot.stroke_confidence = None

    # single sequential decode (CAP_PROP_POS_FRAMES seeking is frame-
    # inaccurate on H.264). Only player CROPS are kept, and each shot is
    # classified — and its crops freed — as soon as the decode passes its
    # window: caching whole frames OOMs on match-length clips (a 12-min
    # 50 fps clip with 394 shots needs ~35 GB of 1080p frames).
    pending: list[dict] = []  # {shot, box, crops, n_expected, origin}
    next_i = 0  # next prepared shot to open
    if prepared:
        cap = cv2.VideoCapture(str(cdir / "video.mp4"))
        last_wanted = prepared[-1][0].hit_frame + reach
        idx = 0
        while idx <= last_wanted:
            ok, frame = cap.read()
            if not ok:
                break
            while (next_i < len(prepared)
                   and prepared[next_i][0].hit_frame - reach <= idx):
                shot, box = prepared[next_i]
                pending.append({"shot": shot, "box": box, "crops": {},
                                "n_expected": 0, "origin": (0, 0)})
                next_i += 1
            for st in pending:
                o = idx - st["shot"].hit_frame
                if -reach <= o <= reach:
                    st["n_expected"] += 1
                    r = _crop(frame, st["box"])
                    if r is not None:
                        st["crops"][o] = r[0]
                        st["origin"] = r[1]
            while pending and pending[0]["shot"].hit_frame + reach <= idx:
                st = pending.pop(0)
                classify(st["shot"], st["box"], st["crops"],
                         st["n_expected"], st["origin"])
                done += 1
                on_progress(0.1 + 0.9 * done / max(len(shots), 1))
            if idx % 200 == 0:  # cancellation checkpoint during quiet spans
                on_progress(0.1 + 0.9 * done / max(len(shots), 1))
            idx += 1
        cap.release()
        # shots whose window ran past the end of the stream
        for st in pending:
            classify(st["shot"], st["box"], st["crops"],
                     st["n_expected"], st["origin"])
            done += 1
            on_progress(0.1 + 0.9 * done / max(len(shots), 1))

    with session() as s:
        for shot in shots:
            s.merge(shot)
        s.commit()
    on_progress(1.0)
    print(f"[classify_strokes] {clip_id}: {updated}/{len(shots)} classified")
    return {}
