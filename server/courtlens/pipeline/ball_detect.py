"""detect_ball stage: run WASB over every frame, write raw detections artifact.

Artifact: <clip_dir>/ball_raw.json
  {"fps": .., "width": .., "height": ..,
   "detections": [[x, y, score] | null, ...],      # top candidate >= 0.5
   "candidates": [[[x, y, peak], ...], ...]}       # up to 3, peak >= 0.2
indexed by frame number. Low-peak candidates exist for trajectory-gated
recovery in build_track: the tracker's Kalman prediction decides whether a
faint blob is the ball. Downstream stages consume this file, so re-running
tracking never needs the GPU again.

GPU accuracy path (OVERLAP + FAR_CROP, padel):
  - Stride-1 overlapping 3-frame windows averaged per frame in fp16 on CUDA
    (eliminates one-sided triplet boundary frames and suppresses transient ghost
    spikes). Processed in fixed-size frame chunks so match-length clips never OOM.
  - When calibrated for padel, an additional strided 512x288 pass on the
    projected far-court ROI (y in [8, 20.5] m) recovers small far-court balls
    without pushing near-court balls out of scale distribution.
"""

import json
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.models_ml.wasb import (
    CANDIDATE_THRESHOLD, FRAMES_IN, INP_H, INP_W, MAX_CANDIDATES,
    SCORE_THRESHOLD, BallDetector, OrtBallDetector, _blobs,
)

# fine-tuned multi-sport weights (train_ball.py) win over the tennis pretrain
WEIGHTS_FINETUNED = WEIGHTS_DIR / "wasb_ball.pt"
WEIGHTS = WEIGHTS_DIR / "wasb_tennis.pth.tar"
WEIGHTS_ONNX = WEIGHTS_DIR / "wasb_ball.onnx"
BATCH_WINDOWS = 8
GPU_BATCH_WINDOWS = 32
CHUNK_FRAMES = 1500  # bounds GPU memory (~600 MB) on hour-long matches
CHUNK_PAD = 4        # overlap padding between chunks so boundaries stay centered

OVERLAP = True       # stride-1 overlapping 3-frame heatmap averaging on CUDA
FAR_CROP = True      # calibrated padel far-court 512x288 ROI pass on CUDA
FAR_CROP_MIN_Y = 8.0
FAR_CROP_SCORE_SCALE = 0.90
FAR_CROP_BOOST_SCALE = 0.95
FAR_CROP_DEDUPE_PX_1920 = 15.0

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


def far_court_roi(cal_res: dict | None, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Project the 3D padel far-half airspace (y in [8, 20.5] m, z in [0, 4.5] m)
    to a 16:9 image crop bbox. Returns None when uncalibrated or when the ROI
    already spans >= 85% of the frame width (no meaningful zoom)."""
    if not cal_res or not cal_res.get("camera_matrix"):
        return None
    k = np.array(cal_res["camera_matrix"], dtype=np.float64)
    d = np.array(cal_res.get("dist_coeffs") or [0, 0, 0, 0, 0], dtype=np.float64)
    rv = np.array(cal_res["rvec"], dtype=np.float64).reshape(3, 1)
    tv = np.array(cal_res["tvec"], dtype=np.float64).reshape(3, 1)
    pts3 = np.array(
        [[x, y, z] for x in (-0.5, 5.0, 10.5) for y in (8.0, 14.0, 20.5) for z in (0.0, 2.5, 4.5)],
        dtype=np.float64,
    )
    uv, _ = cv2.projectPoints(pts3, rv, tv, k, d)
    uv = uv.reshape(-1, 2)
    x0 = max(0, int(np.floor(uv[:, 0].min())))
    x1 = min(width, int(np.ceil(uv[:, 0].max())))
    y0 = max(0, int(np.floor(uv[:, 1].min())))
    y1 = min(height, int(np.ceil(uv[:, 1].max())))
    bw, bh = x1 - x0, y1 - y0
    if bw < 100 or bh < 60:
        return None
    target_w = max(bw, int(round(bh * 16 / 9)))
    target_h = int(round(target_w * 9 / 16))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx0 = max(0, min(width - target_w, int(round(cx - target_w / 2.0))))
    ry0 = max(0, min(height - target_h, int(round(cy - target_h / 2.0))))
    rx1 = min(width, rx0 + target_w)
    ry1 = min(height, ry0 + target_h)
    if (rx1 - rx0) >= 0.85 * width:
        return None
    return (rx0, ry0, rx1, ry1)


def merge_far_crop_candidates(
    full_cands: list[list[float]],
    crop_blobs: list[tuple[float, float, float]],
    roi: tuple[int, int, int, int],
    width: int,
    mapper=None,
) -> list[list[float]]:
    """Merge far-court ROI blobs into full-frame candidates, keeping top MAX_CANDIDATES."""
    x0, y0, x1, y1 = roi
    csx, csy = (x1 - x0) / INP_W, (y1 - y0) / INP_H
    scale_1920 = 1920.0 / width
    out = [list(c) for c in full_cands]
    for x, y, s in crop_blobs:
        fx, fy = x * csx + x0, y * csy + y0
        if mapper is not None:
            cy = float(mapper.to_court(np.array([[fx, fy]]))[0, 1])
            if cy < FAR_CROP_MIN_Y:
                continue
        dup = None
        for q in out:
            if np.hypot(fx - q[0], fy - q[1]) * scale_1920 < FAR_CROP_DEDUPE_PX_1920:
                dup = q
                break
        if dup is not None:
            dup[2] = max(dup[2], s * FAR_CROP_BOOST_SCALE)
        else:
            out.append([fx, fy, s * FAR_CROP_SCORE_SCALE])
    out.sort(key=lambda z: -z[2])
    return out[:MAX_CANDIDATES]


def _clip_calibration(clip_id: str) -> tuple[str | None, dict | None]:
    try:
        from sqlmodel import select
        from courtlens.db import session
        from courtlens.db.models import Calibration
        with session() as s:
            cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
            if cal is not None:
                return cal.sport, json.loads(cal.result_json)
    except Exception:
        pass
    return None, None


def _run_overlap_cuda(
    video_path: Path,
    detector: BallDetector,
    cal_res: dict | None,
    sport: str | None,
    on_progress: Callable[[float], None],
) -> tuple[float, int, int, list[list[float] | None], list[list[list[float]]]]:
    """Chunked fp16 CUDA pass: stride-1 overlapping full-frame average + optional far-court ROI."""
    import torch
    from courtlens.court.calibrate import CourtMapper

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video.mp4")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    roi = far_court_roi(cal_res, width, height) if (FAR_CROP and sport == "padel") else None
    mapper = CourtMapper(cal_res) if (roi is not None and cal_res is not None) else None
    sx, sy = width / INP_W, height / INP_H
    stride_t = 2 if fps >= 45 else 1

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

    def to_gpu_fp16(rgb_list: list[np.ndarray]) -> torch.Tensor:
        u8 = torch.from_numpy(np.stack(rgb_list)).to("cuda", non_blocking=True)
        t = u8.permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        return t.sub_(mean).div_(std)

    def infer_overlap(t_gpu: torch.Tensor) -> np.ndarray:
        n = t_gpu.shape[0]
        acc = torch.zeros((n, INP_H, INP_W), device="cuda", dtype=torch.float32)
        cnt = torch.zeros(n, device="cuda", dtype=torch.float32)
        starts = list(range(max(1, n - 2)))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(starts), GPU_BATCH_WINDOWS):
                bs = starts[i:i + GPU_BATCH_WINDOWS]
                i0 = torch.tensor(bs, device="cuda")
                i1 = (i0 + 1).clamp(max=n - 1)
                i2 = (i0 + 2).clamp(max=n - 1)
                inp = torch.cat([t_gpu[i0], t_gpu[i1], t_gpu[i2]], dim=1)
                hms = torch.sigmoid(detector.model(inp)[0]).float()
                acc.index_add_(0, i0, hms[:, 0])
                acc.index_add_(0, i1, hms[:, 1])
                acc.index_add_(0, i2, hms[:, 2])
                ones = torch.ones(len(bs), device="cuda")
                cnt.index_add_(0, i0, ones)
                cnt.index_add_(0, i1, ones)
                cnt.index_add_(0, i2, ones)
        acc /= cnt.clamp(min=1.0).view(-1, 1, 1)
        return acc.cpu().numpy()

    def infer_nonov(t_gpu: torch.Tensor) -> np.ndarray:
        n = t_gpu.shape[0]
        out = torch.zeros((n, INP_H, INP_W), device="cuda", dtype=torch.float32)
        triplets = []
        for ph in range(stride_t):
            seq = list(range(ph, n, stride_t))
            for i in range(0, len(seq), 3):
                chunk = seq[i:i + 3]
                while len(chunk) < 3:
                    chunk.append(chunk[-1])
                triplets.append(chunk)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(triplets), GPU_BATCH_WINDOWS):
                ch = triplets[i:i + GPU_BATCH_WINDOWS]
                i0 = torch.tensor([c[0] for c in ch], device="cuda")
                i1 = torch.tensor([c[1] for c in ch], device="cuda")
                i2 = torch.tensor([c[2] for c in ch], device="cuda")
                inp = torch.cat([t_gpu[i0], t_gpu[i1], t_gpu[i2]], dim=1)
                hms = torch.sigmoid(detector.model(inp)[0]).float()
                out[i0] = hms[:, 0]
                out[i1] = hms[:, 1]
                out[i2] = hms[:, 2]
        return out.cpu().numpy()

    detections: list[list[float] | None] = []
    candidates: list[list[list[float]]] = []
    tail_full: list[np.ndarray] = []
    tail_crop: list[np.ndarray] = []
    n_read = 0

    def process_chunk(full_buf: list[np.ndarray], crop_buf: list[np.ndarray], skip_head: int) -> None:
        if not full_buf:
            return
        t_full = to_gpu_fp16(full_buf)
        hm_full = infer_overlap(t_full)
        del t_full
        hm_crop = None
        if roi is not None and crop_buf:
            t_crop = to_gpu_fp16(crop_buf)
            hm_crop = infer_nonov(t_crop)
            del t_crop
        for f in range(skip_head, len(full_buf)):
            cands = [
                [x * sx, y * sy, s]
                for x, y, s in _blobs(hm_full[f], threshold=CANDIDATE_THRESHOLD, max_candidates=MAX_CANDIDATES)
            ]
            if hm_crop is not None and roi is not None:
                crop_b = _blobs(hm_crop[f], threshold=CANDIDATE_THRESHOLD, max_candidates=MAX_CANDIDATES)
                cands = merge_far_crop_candidates(cands, crop_b, roi, width, mapper)
            candidates.append(cands)
            top = cands[0] if cands and cands[0][2] > SCORE_THRESHOLD else None
            detections.append(list(top) if top else None)

    full_buf: list[np.ndarray] = []
    crop_buf: list[np.ndarray] = []
    skip_head = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_read += 1
        full_buf.append(cv2.cvtColor(cv2.resize(frame, (INP_W, INP_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        if roi is not None:
            x0, y0, x1, y1 = roi
            crop_buf.append(cv2.cvtColor(
                cv2.resize(frame[y0:y1, x0:x1], (INP_W, INP_H), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            ))
        if len(full_buf) >= CHUNK_FRAMES + skip_head:
            # Keep CHUNK_PAD trailing frames to overlap into the next chunk
            keep = min(CHUNK_PAD, len(full_buf))
            tail_full = full_buf[-keep:]
            tail_crop = crop_buf[-keep:] if roi is not None else []
            # Emit up to len - keep//2 so boundary frames stay centered; next chunk skips them
            # Simpler exact rule: emit all frames in [skip_head, len(full_buf) - keep // 2)
            # except on final flush where we emit through the end.
            half_pad = keep // 2
            process_chunk(full_buf, crop_buf, skip_head)
            if half_pad > 0:
                detections = detections[:-half_pad]
                candidates = candidates[:-half_pad]
            full_buf = list(tail_full)
            crop_buf = list(tail_crop)
            skip_head = keep - half_pad
            on_progress(min(n_read / total, 0.99))
    cap.release()
    if len(full_buf) > skip_head:
        process_chunk(full_buf, crop_buf, skip_head)
    return fps, width, height, detections, candidates


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    detector = _get_detector()
    use_overlap_cuda = (
        OVERLAP
        and not isinstance(detector, OrtBallDetector)
        and getattr(detector, "device", "cpu") == "cuda"
    )
    if use_overlap_cuda:
        sport, cal_res = _clip_calibration(clip_id)
        fps, width, height, detections, candidates = _run_overlap_cuda(
            cdir / "video.mp4", detector, cal_res, sport, on_progress
        )
    else:
        cap = cv2.VideoCapture(str(cdir / "video.mp4"))
        if not cap.isOpened():
            raise RuntimeError("cannot open video.mp4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        detections = []
        candidates = []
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
