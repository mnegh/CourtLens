"""detect_play_state stage: p(live) over the clip, and the gate helpers that use it.

Padel clips on a CUDA GPU only (the DINOv2-large pass is ~4-5 min per hour of
video on an RTX 3080 Ti); otherwise the stage writes nothing and the gate is a
no-op. Output: <clip>/play_state.json with sample frames, p(live) per sample
(HMM-smoothed; the classifier output is kept as p_live_raw) and the decision
threshold.

Gate (measured on the unseen-venue benchmark, the unseen-venue benchmark notes
2026-11-28): auto events with p(live) < threshold are dropped in detect_events
(manual events always stay); rallies are split at predicted dead stretches and
never extend into them.
"""
import json
from pathlib import Path
from typing import Callable

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import session
from courtlens.db.models import Calibration

ENABLED = True  # module switch for experiments / CPU-only deployments


def _sport(clip_id: str):
    with session() as s:
        cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
        return cal.sport if cal else None


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    from courtlens.models_ml import live_play as lp
    cdir = clip_dir(clip_id)
    out = cdir / "play_state.json"
    out.unlink(missing_ok=True)  # never gate with a stale result
    reason = None
    if not ENABLED:
        reason = "disabled"
    elif _sport(clip_id) != "padel":
        reason = "not padel"
    elif not lp.Classifier.available():
        reason = "no weights"
    else:
        import torch
        if not torch.cuda.is_available():
            reason = "no CUDA"
    if reason:
        print(f"[detect_play_state] {clip_id}: skipped ({reason})", flush=True)
        on_progress(1.0)
        return {"skipped": reason}

    video = cdir / "video.mp4"
    cache = cdir / "live_play_emb.npz"  # embeddings survive recalibration (sport/threshold re-runs)
    key = np.array([video.stat().st_size, int(video.stat().st_mtime), lp.INP_W, lp.INP_H])
    if cache.exists():
        c = np.load(cache)
        if c["key"].shape == key.shape and np.array_equal(c["key"], key) and str(c["backbone"]) == lp.BACKBONE:
            frames, emb, fps, step = c["frames"].tolist(), c["emb"], float(c["fps"]), int(c["step"])
        else:
            cache.unlink()
    if not cache.exists():
        frames, emb, fps, step = _embed(video, lp, on_progress)
        if not frames:
            on_progress(1.0)
            return {"skipped": "no frames"}
        np.savez(cache, key=key, backbone=lp.BACKBONE, frames=np.array(frames), emb=emb, fps=fps, step=step)
    clf = lp.Classifier()
    p_raw = clf.predict(lp.temporal_features(emb, fps / step))
    p = lp.hmm_smooth(p_raw, lp.SWITCH)
    out.write_text(json.dumps(dict(model=lp.WEIGHTS.name, backbone=lp.BACKBONE, fps=fps, step=step,
                                   threshold=clf.threshold, switch=lp.SWITCH, frames=frames,
                                   p_live=[round(float(v), 4) for v in p],
                                   p_live_raw=[round(float(v), 4) for v in p_raw])))
    live = float(np.mean(p >= clf.threshold))
    print(f"[detect_play_state] {clip_id}: {len(frames)} samples, {live:.0%} live", flush=True)
    on_progress(1.0)
    return {"samples": len(frames), "live_share": live}


def _embed(video: Path, lp, on_progress):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("cannot open video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / lp.RATE_HZ))
    emb_model = lp.Embedder()
    frames, embs, batch = [], [], []
    try:
        f = 0
        while cap.grab():
            if f % step == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                batch.append(lp.Embedder.prepare(img))
                frames.append(f)
                if len(batch) == 32:
                    embs.append(emb_model(batch))
                    batch = []
                    on_progress(0.9 * f / max(1, n))
            f += 1
        if batch:
            embs.append(emb_model(batch))
    finally:
        cap.release()
        emb_model.close()
    return frames, (np.vstack(embs) if embs else np.zeros((0, 2048), np.float16)), fps, step


def load(cdir: Path):
    """(p_live(frame) callable, threshold) or None when the stage did not run."""
    f = cdir / "play_state.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    fr, pv = np.asarray(d["frames"], float), np.asarray(d["p_live"], float)
    return (lambda frame: float(np.interp(frame, fr, pv))), float(d["threshold"])


def gate_events(events: list[dict], cdir: Path) -> tuple[list[dict], list[dict]]:
    """Drop events in predicted dead play. Returns (kept, removed)."""
    ps = load(cdir)
    if ps is None:
        return events, []
    p, thr = ps
    kept, removed = [], []
    for ev in events:
        (kept if p(ev["frame"]) >= thr else removed).append(ev)
    return kept, removed


def dead_runs(cdir: Path, n_frames: int) -> list[tuple[int, int]]:
    """Maximal [a, b] frame runs with p(live) < threshold."""
    ps = load(cdir)
    if ps is None:
        return []
    p, thr = ps
    d = json.loads((cdir / "play_state.json").read_text())
    fr = np.arange(n_frames)
    dead = np.interp(fr, d["frames"], d["p_live"]) < thr
    runs, start = [], None
    for f, v in enumerate(dead):
        if v and start is None:
            start = f
        elif not v and start is not None:
            runs.append((start, f - 1))
            start = None
    if start is not None:
        runs.append((start, n_frames - 1))
    return runs
