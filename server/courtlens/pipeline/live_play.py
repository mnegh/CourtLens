"""detect_play_state stage: p(live) over the clip, and the gate helpers that use it.

Padel clips: fuses DINOv2-large visual embeddings (GPU, 7.5 Hz, cached per clip)
with venue-invariant physical signals from track.json + players.json (ball speed,
in-box share, court speed, net crossings, player speed/spread, swing density; no
audio), then applies two-state HMM smoothing. On CPU-only deployments (no CUDA),
falls back to the structured physical classifier when track + players artifacts
exist.

Output: <clip>/play_state.json with sample frames, p(live) per sample
(HMM-smoothed; the pre-HMM fused/raw output is kept as p_live_raw) and the
decision threshold.

Gate: auto events with p(live) < threshold are dropped in detect_events (manual
events always stay); rallies are split at predicted dead stretches and never
extend into them.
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
STRUCT_ENABLED = True  # fuse venue-invariant physical signals with DINOv2


def _sport(clip_id: str):
    with session() as s:
        cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
        return cal.sport if cal else None


def _calibration_res(clip_id: str) -> dict | None:
    try:
        with session() as s:
            cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
            return json.loads(cal.result_json) if cal else None
    except Exception:
        return None


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    from courtlens.models_ml import live_play as lp

    cdir = clip_dir(clip_id)
    out = cdir / "play_state.json"
    out.unlink(missing_ok=True)  # never gate with a stale result

    if not ENABLED:
        print(f"[detect_play_state] {clip_id}: skipped (disabled)", flush=True)
        on_progress(1.0)
        return {"skipped": "disabled"}
    if _sport(clip_id) != "padel":
        print(f"[detect_play_state] {clip_id}: skipped (not padel)", flush=True)
        on_progress(1.0)
        return {"skipped": "not padel"}

    has_dino_weights = lp.Classifier.available()
    import torch
    has_cuda = bool(torch.cuda.is_available())
    can_dino = has_dino_weights and has_cuda

    track_file = cdir / "track.json"
    players_file = cdir / "players.json"
    can_struct = (
        STRUCT_ENABLED
        and lp.StructClassifier.available()
        and track_file.exists()
        and players_file.exists()
    )

    if not can_dino and not can_struct:
        reason = "no weights" if not has_dino_weights else "no CUDA"
        print(f"[detect_play_state] {clip_id}: skipped ({reason})", flush=True)
        on_progress(1.0)
        return {"skipped": reason}

    frames: list[int] = []
    fps = 30.0
    step = 4
    p_dino: np.ndarray | None = None
    clf = None

    if can_dino:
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
        p_dino = clf.predict(lp.temporal_features(emb, fps / step))

    p_struct: np.ndarray | None = None
    sclf = None
    if can_struct:
        from courtlens.court.calibrate import CourtMapper
        from courtlens.court.spec import get_spec

        track = json.loads(track_file.read_text())
        pdata = json.loads(players_file.read_text())
        if not frames:
            fps = float(track.get("fps") or 30.0)
            step = max(1, round(fps / lp.RATE_HZ))
            frames = list(range(0, len(track["points"]), step))
        if frames:
            cal_res = _calibration_res(clip_id)
            mapper = CourtMapper(cal_res) if cal_res else None
            net_y = get_spec("padel").length / 2.0
            sclf = lp.StructClassifier()
            feats = lp.extract_struct_features(track, pdata, frames, mapper, net_y=net_y)
            p_struct = sclf.predict(feats)

    if not frames:
        on_progress(1.0)
        return {"skipped": "no frames"}

    if p_dino is not None and p_struct is not None:
        p_raw = lp.fuse_probabilities(p_dino, p_struct, sclf.fuse_dino_weight)
        threshold = sclf.fuse_threshold
        mode = "fused"
        model_name = f"{lp.WEIGHTS.name}+{lp.STRUCT_WEIGHTS.name}"
    elif p_dino is not None:
        p_raw = p_dino
        threshold = clf.threshold
        mode = "dino"
        model_name = lp.WEIGHTS.name
    else:
        p_raw = p_struct
        threshold = sclf.threshold
        mode = "struct"
        model_name = lp.STRUCT_WEIGHTS.name

    p = lp.hmm_smooth(p_raw, lp.SWITCH)
    payload = dict(
        model=model_name,
        mode=mode,
        backbone=lp.BACKBONE if p_dino is not None else None,
        fps=fps,
        step=step,
        threshold=threshold,
        switch=lp.SWITCH,
        frames=frames,
        p_live=[round(float(v), 4) for v in p],
        p_live_raw=[round(float(v), 4) for v in p_raw],
    )
    if p_dino is not None:
        payload["p_live_dino"] = [round(float(v), 4) for v in p_dino]
    if p_struct is not None:
        payload["p_live_struct"] = [round(float(v), 4) for v in p_struct]
    out.write_text(json.dumps(payload))
    live = float(np.mean(p >= threshold))
    print(f"[detect_play_state] {clip_id}: {len(frames)} samples ({mode}), {live:.0%} live", flush=True)
    on_progress(1.0)
    return {"samples": len(frames), "live_share": live, "mode": mode}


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
