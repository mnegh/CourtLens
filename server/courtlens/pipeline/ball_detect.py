"""detect_ball stage: run WASB over every frame, write raw detections artifact.

Artifact: <clip_dir>/ball_raw.json
  {"fps": .., "width": .., "height": ..,
   "detections": [[x, y, score] | null, ...],      # top candidate >= 0.5
   "candidates": [[[x, y, peak], ...], ...]}       # up to 3, peak >= 0.2
indexed by frame number. Low-peak candidates exist for trajectory-gated
recovery in build_track: the tracker's Kalman prediction decides whether a
faint blob is the ball. Downstream stages consume this file, so re-running
tracking never needs the GPU again.
"""

import json
import os
from typing import Callable

import cv2

from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.models_ml.wasb import (
    FRAMES_IN, SCORE_THRESHOLD, BallDetector, OrtBallDetector,
)

# fine-tuned multi-sport weights (train_ball.py) win over the tennis pretrain
WEIGHTS_FINETUNED = WEIGHTS_DIR / "wasb_ball.pt"
WEIGHTS = WEIGHTS_DIR / "wasb_tennis.pth.tar"
WEIGHTS_ONNX = WEIGHTS_DIR / "wasb_ball.onnx"
BATCH_WINDOWS = 8

_detector: BallDetector | None = None


def _get_detector() -> BallDetector:
    """Torch by default; COURTLENS_BALL_BACKEND=ort runs the exported ONNX
    graph through ONNX Runtime instead (the P6 edge path — detection
    parity graded by scripts/export_onnx.py, which also creates the
    artifact)."""
    global _detector
    if _detector is None:
        if os.environ.get("COURTLENS_BALL_BACKEND") == "ort":
            if not WEIGHTS_ONNX.exists():
                raise RuntimeError(
                    f"{WEIGHTS_ONNX} missing — run scripts/export_onnx.py"
                )
            _detector = OrtBallDetector(WEIGHTS_ONNX)
        else:
            weights = WEIGHTS_FINETUNED if WEIGHTS_FINETUNED.exists() else WEIGHTS
            if not weights.exists():
                raise RuntimeError(
                    f"ball weights missing at {weights} — run scripts/download_weights.py"
                )
            _detector = BallDetector(weights)
    return _detector


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    cap = cv2.VideoCapture(str(cdir / "video.mp4"))
    if not cap.isOpened():
        raise RuntimeError("cannot open video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    detector = _get_detector()
    detections: list[list[float] | None] = []
    candidates: list[list[list[float]]] = []
    window: list = []
    batch: list[list] = []
    n_read = 0

    def flush() -> None:
        nonlocal batch
        if not batch:
            return
        for cands in detector.detect_windows(batch, (width, height)):
            candidates.append([list(c) for c in cands])
            top = cands[0] if cands and cands[0][2] > SCORE_THRESHOLD else None
            detections.append(list(top) if top else None)
        batch = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_read += 1
        window.append(frame)
        if len(window) == FRAMES_IN:
            batch.append(window)
            window = []
            if len(batch) >= BATCH_WINDOWS:
                flush()
                on_progress(min(n_read / total, 0.99))
    # Tail: pad the last partial window by repeating its final frame.
    tail = len(window)
    if tail:
        window += [window[-1]] * (FRAMES_IN - tail)
        batch.append(window)
    flush()
    if tail:
        detections = detections[: n_read]  # drop padded outputs
        candidates = candidates[: n_read]
    cap.release()

    artifact = {
        "fps": fps,
        "width": width,
        "height": height,
        "detections": detections,
        "candidates": candidates,
    }
    (cdir / "ball_raw.json").write_text(json.dumps(artifact))
    on_progress(1.0)

    n_hits = sum(1 for d in detections if d)
    print(f"[detect_ball] {clip_id}: {n_hits}/{len(detections)} frames with ball")
    return {}
