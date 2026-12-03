"""Hit proposals from player swings (padel), using the stored 10 Hz poses.

The trajectory path never proposes about half of the missed hits (the ball is
hidden or the track breaks at contact). The shipped padel stroke model, scored
densely on every player from the poses detect_players already stored (keypoints
linearly interpolated between pose frames; no new pose pass, ~1 CPU-min per hour
of video), flags swings. Local maxima of p_swing >= SWING_THRESHOLD (NMS
+-NMS_S) with no other event within +-GAP_S become `hit` events attributed to
the swinging player. They then pass the live-play gate like every other event.

Unseen-venue test (the unseen-venue benchmark notes 2026-11-28), with the gate: recall
0.515 -> 0.588 (CI +0.027..+0.125), precision 0.338 -> 0.343. On by default for padel since 2026-11-28 (ENABLED).
"""
import numpy as np

from courtlens.models_ml.stroke_features import (
    BALL_SPAN, DELTA_SPANS, PADEL_STROKE_CLASSES, ball_features, temporal_features)

ENABLED = True
SWING_THRESHOLD = 0.95  # chosen on the train venues (F1 max), scored once on test
NMS_S = 0.3
GAP_S = 0.25
REF_FPS = 30.0
MIN_BOX_H = 40


def swing_series(track: dict, pdata: dict, booster) -> tuple[list[int], np.ndarray, list]:
    """(frames, p_swing, pid) every fs frames: max stroke-class probability over players."""
    stride, points, fps = pdata["stride"], track["points"], track["fps"]
    fs = max(1, round(fps / REF_FPS))
    spans = [s * fs for s in DELTA_SPANS]
    bspan = BALL_SPAN * fs
    n = len(points)
    n_stroke = PADEL_STROKE_CLASSES.index("ready_position")
    tracks: dict = {}
    for k, ps in pdata["frames"].items():
        for p in ps:
            if p.get("kps") and p.get("pid") and p["box"][3] - p["box"][1] >= MIN_BOX_H:
                tracks.setdefault(p["pid"], {})[int(k)] = np.array(p["kps"], dtype=np.float64)

    def interp(tk, f):
        lo = (f // stride) * stride
        if f == lo:
            return tk.get(f)
        a, b = tk.get(lo), tk.get(lo + stride)
        if a is None or b is None:
            return None
        w = (f - lo) / stride
        return (1 - w) * a + w * b

    def ball_at(f):
        return np.array(points[f], dtype=np.float64) if 0 <= f < n and points[f] is not None else None

    frames = list(range(0, n, fs))
    p = np.zeros(len(frames))
    who: list = [None] * len(frames)
    rows, idx = [], []
    for pid, tk in tracks.items():
        for i, t in enumerate(frames):
            mid = interp(tk, t)
            if mid is None:
                continue
            ft = temporal_features(mid, [(interp(tk, t - s), interp(tk, t + s)) for s in spans])
            if ft is None:
                continue
            rows.append(np.concatenate([ft, ball_features(mid, ball_at(t - bspan), ball_at(t), ball_at(t + bspan))]))
            idx.append((i, pid))
    if rows:
        for (i, pid), v in zip(idx, booster.predict(np.array(rows))[:, :n_stroke].max(1)):
            if v > p[i]:
                p[i], who[i] = float(v), pid
    return frames, p, who


def load_booster():
    import lightgbm as lgb

    from courtlens.pipeline.strokes import MODEL_PATHS
    if not MODEL_PATHS["padel"].exists():
        return None
    return lgb.Booster(model_file=str(MODEL_PATHS["padel"]))


def compute_series(track: dict, pdata: dict, booster=None):
    """swing_series with the shipped padel stroke model; None when the model is missing."""
    booster = booster if booster is not None else load_booster()
    return None if booster is None else swing_series(track, pdata, booster)


def propose(events: list[dict], track: dict, pdata: dict, mapper=None, booster=None, series=None) -> list[dict]:
    """New `hit` events at swing peaks with no existing event nearby."""
    if series is None:
        series = compute_series(track, pdata, booster)
        if series is None:
            return []
    fps = track["fps"]
    frames, p, who = series
    taken: list[int] = []
    for i in np.argsort(-p):
        if p[i] < SWING_THRESHOLD:
            break
        if all(abs(frames[i] - frames[j]) > NMS_S * fps for j in taken):
            taken.append(int(i))
    existing = [e["frame"] for e in events]
    out = []
    for i in sorted(taken, key=lambda j: frames[j]):
        f = frames[i]
        if any(abs(f - e) <= GAP_S * fps for e in existing):
            continue
        pid = who[i]
        ev = dict(frame=f, type="hit", confidence=round(float(p[i]), 3), player_id=pid,
                  player=pid.split("_")[0] if pid and pid.split("_")[0] in ("near", "far") else None)
        pt = track["points"][f] if f < len(track["points"]) else None
        if mapper is not None and pt is not None:
            c = mapper.to_court(np.array([pt[:2]]))
            ev["court_x"], ev["court_y"] = float(c[0, 0]), float(c[0, 1])
        out.append(ev)
    return out
