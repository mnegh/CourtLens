"""Learned false-event filter with player context (padel, experimental).

The trajectory-only event classifier cannot tell a ball in play from one that
is held, bounced or tapped between points, from ball-coloured clothing or from
a racket face. Those false events sit on or next to a player, so this filter
scores every detected event with player-context features and drops the ones
below a learned threshold.

The weights are a standardised logistic regression stored as JSON
(`WEIGHTS_DIR/event_context_filter_padel.json`), fitted by
event_filter.py on exhaustively labelled train
venues, where every unmatched prediction is a true negative. The threshold is
chosen by leave-one-venue-out on those venues.
"""
import json
from pathlib import Path
from typing import Callable

import numpy as np

from courtlens.config import WEIGHTS_DIR

FILTER_PATH = WEIGHTS_DIR / "event_context_filter_padel.json"
# Same features, refitted on events that survived the live-play gate (and swing
# proposals); applied after the gate whenever the gate ran. Unseen-venue test:
# F1 +0.050 (CI +0.025..+0.077), the unseen-venue benchmark notes 2026-11-28.
POST_GATE_PATH = WEIGHTS_DIR / "event_context_filter_gated_padel.json"
POST_GATE_ENABLED = True
EVENT_TYPES = ("hit", "floor_bounce", "wall_bounce")
FEATURES = ("is_hit", "is_floor", "is_wall", "confidence", "speed_pre", "speed_post",
            "speed_max", "in_box", "dist_player", "tracked", "near_events")
RICH_FEATURES = FEATURES + (
    "p_live", "p_live_min", "dt_same", "dt_any", "near_05", "stronger_near",
    "turn_deg", "quad_rms", "bbox_span", "acc_frac", "seg_edge_s", "out_m", "p_swing",
)


def boxes_lookup(pframes: dict[int, list], stride: int) -> Callable[[int], list]:
    """Player boxes at a frame (detect_players runs every `stride` frames)."""
    return lambda i: [p["box"] for p in pframes.get(int(round(i / stride)) * stride, [])]


def event_features(event: dict, pts: list, fps: float, width: int, boxes_at: Callable[[int], list],
                   all_frames: list[int]) -> list[float]:
    """Features of one event; `pts` are per-frame ball points or None.

    Ball speeds are in 1920-px-wide image widths per second, so the features
    do not depend on resolution or frame rate."""
    f = event["frame"]
    half = round(0.5 * fps)
    idx = [i for i in range(max(0, f - half), min(len(pts), f + half + 1)) if pts[i] is not None]
    pre = [i for i in idx if i < f]
    post = [i for i in idx if i > f]

    def speed(span):
        if len(span) < 2:
            return 0.0
        px_per_frame = np.linalg.norm(np.subtract(pts[span[-1]], pts[span[0]])) / max(1, span[-1] - span[0])
        return float(px_per_frame * fps * 1920 / width)
    sp_pre, sp_post = speed(pre), speed(post)
    inside = sum(any(b[0] <= pts[i][0] <= b[2] and b[1] <= pts[i][1] <= b[3] for b in boxes_at(i))
                 for i in idx)
    dist = 5.0  # in player-box heights; 5 = no player near or no ball at the event
    if 0 <= f < len(pts) and pts[f] is not None:
        x, y = pts[f]
        for b in boxes_at(f):
            dist = min(dist, np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2) / max(1.0, b[3] - b[1]))
    near = sum(1 for g in all_frames if abs(g - f) <= fps) - 1
    kind = event["type"]
    return [float(kind == "hit"), float(kind == "floor_bounce"), float(kind == "wall_bounce"),
            float(event.get("confidence", 0.5)), sp_pre, sp_post, max(sp_pre, sp_post),
            inside / max(1, len(idx)), float(dist), len(idx) / (2 * half + 1), float(near)]


def rich_event_features(
    event: dict,
    track: dict,
    pframes: dict[int, list],
    stride: int,
    all_events: list[dict],
    *,
    mapper=None,
    spec=None,
    p_live_at: Callable[[float], float] | None = None,
    swing_series=None,
) -> list[float]:
    """24 venue-invariant physical, kinematic, player, live-play, and duplicate
    features for post-gate event filtering (no audio)."""
    from courtlens.pipeline.events import fit_poly_trajectory

    pts = track.get("points_raw") or track["points"]
    pts_sm = track["points"]
    acc = track.get("accepted") or [p is not None for p in pts]
    segs = track.get("segments") or []
    fps = float(track["fps"])
    width = float(track["width"])
    height = float(track.get("height") or 1080.0)
    scale = max(width, height) / 1920.0
    k = max(1, round(fps / 30.0))
    f = event["frame"]
    boxes_at = boxes_lookup(pframes, stride)
    all_frames = [e["frame"] for e in all_events]

    base = event_features(event, pts_sm, fps, int(width), boxes_at, all_frames)

    if p_live_at is not None:
        pl_now = float(p_live_at(f))
        pl_min = float(min(p_live_at(f - round(0.5 * fps)), pl_now, p_live_at(f + round(0.5 * fps))))
    else:
        pl_now = pl_min = 1.0

    same_gaps = [abs(e["frame"] - f) / fps for e in all_events if e["frame"] != f and e["type"] == event["type"]]
    any_gaps = [abs(e["frame"] - f) / fps for e in all_events if e["frame"] != f]
    dt_same = min(2.0, min(same_gaps) if same_gaps else 2.0)
    dt_any = min(2.0, min(any_gaps) if any_gaps else 2.0)
    near_05 = sum(1 for g in any_gaps if g <= 0.5)
    stronger_near = float(any(
        e["frame"] != f
        and abs(e["frame"] - f) <= 0.45 * fps
        and e["type"] == event["type"]
        and float(e.get("confidence", 0.5)) > float(event.get("confidence", 0.5)) - 0.02
        for e in all_events
    ))

    win = [g for g in range(max(0, f - 4 * k), min(len(pts), f + 4 * k + 1)) if pts[g] is not None and acc[g]]
    pre = [g for g in win if g < f]
    post = [g for g in win if g > f]
    turn_deg = 0.0
    if len(pre) >= 2 and len(post) >= 2:
        _, vl, _ = fit_poly_trajectory(pts, pre[-4:], deg=1)
        _, vr, _ = fit_poly_trajectory(pts, post[:4], deg=1)
        v1, v2 = vl(f), vr(f)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            turn_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))))

    quad_rms = 10.0
    if len(win) >= 5 and len(pre) >= 2 and len(post) >= 2:
        _, _, rms = fit_poly_trajectory(pts, win, deg=2)
        quad_rms = min(30.0, rms / scale)

    r4 = round(0.4 * fps)
    w_pts = [pts[g] for g in range(max(0, f - r4), min(len(pts), f + r4 + 1)) if pts[g] is not None]
    if len(w_pts) >= 2:
        arr = np.asarray(w_pts, dtype=np.float64)
        bbox_span = float(np.hypot(np.ptp(arr[:, 0]), np.ptp(arr[:, 1])) / width)
    else:
        bbox_span = 0.0

    r2 = max(2, round(0.2 * fps))
    rng2 = range(max(0, f - r2), min(len(pts), f + r2 + 1))
    acc_frac = sum(1 for g in rng2 if acc[g] and pts[g] is not None) / max(1, len(rng2))

    seg = next(((s, e) for s, e in segs if s <= f <= e), None)
    seg_edge_s = min(1.0, min(f - seg[0], seg[1] - f) / fps) if seg is not None else 0.0

    out_m = 0.0
    if mapper is not None and spec is not None and 0 <= f < len(pts) and pts[f] is not None:
        c = mapper.to_court(np.array([pts[f]]))[0]
        out_m = min(
            10.0,
            max(0.0, -float(c[0]), float(c[0]) - spec.width, -float(c[1]), float(c[1]) - spec.length),
        )

    p_sw = 0.0
    if swing_series is not None:
        sfr, sp, _ = swing_series
        m = np.abs(np.asarray(sfr) - f) <= 0.15 * fps
        if m.any():
            p_sw = float(np.asarray(sp)[m].max())

    return base + [
        pl_now, pl_min, dt_same, dt_any, float(near_05), stronger_near,
        turn_deg / 180.0, quad_rms, bbox_span, acc_frac, seg_edge_s,
        out_m, p_sw,
    ]


def load_filter(path: Path | None = None) -> dict | None:
    path = path or FILTER_PATH
    if not path.exists():
        return None
    model = json.loads(path.read_text())
    feats = tuple(model["features"])
    if model.get("model_type") == "lgbm":
        if feats != RICH_FEATURES:
            raise ValueError(f"{path}: feature list {model['features']} does not match {RICH_FEATURES}")
        import lightgbm as lgb

        mfile = path.parent / model["model_file"]
        if not mfile.exists():
            return None
        model["_booster"] = lgb.Booster(model_file=str(mfile))
        return model
    if feats != FEATURES:
        raise ValueError(f"{path}: feature list {model['features']} does not match {FEATURES}")
    return model


def scores(model: dict, X) -> np.ndarray:
    if model.get("model_type") == "lgbm":
        arr = np.asarray(X, float).reshape(-1, len(RICH_FEATURES))
        return np.asarray(model["_booster"].predict(arr), dtype=float)
    X = (np.asarray(X, float).reshape(-1, len(FEATURES)) - model["mean"]) / model["scale"]
    return 1.0 / (1.0 + np.exp(-(X @ np.asarray(model["coef"]) + model["intercept"])))


def filter_events(
    events: list[dict],
    track: dict,
    pframes: dict[int, list],
    stride: int,
    model: dict,
    protected: set[int] = frozenset(),
    *,
    mapper=None,
    spec=None,
    play_state=None,
    swing_series=None,
) -> tuple[list[dict], list[dict]]:
    """Drop events scoring below the model threshold; returns (kept, audit of dropped).

    `protected` frames (e.g. reviewed events) are never dropped.
    """
    if not events:
        return events, []
    is_rich = tuple(model["features"]) == RICH_FEATURES
    if is_rich:
        p_live_at = play_state[0] if play_state is not None else None
        X = [
            rich_event_features(
                ev, track, pframes, stride, events,
                mapper=mapper, spec=spec, p_live_at=p_live_at, swing_series=swing_series,
            )
            for ev in events
        ]
        feat_names = RICH_FEATURES
    else:
        boxes_at = boxes_lookup(pframes, stride)
        frames = [ev["frame"] for ev in events]
        X = [event_features(ev, track["points"], track["fps"], track["width"], boxes_at, frames)
             for ev in events]
        feat_names = FEATURES
    p = scores(model, X)
    kept, dropped = [], []
    for ev, s, x in zip(events, p, X):
        if s >= model["threshold"] or ev["frame"] in protected:
            kept.append(ev)
        else:
            dropped.append(dict(frame=ev["frame"], type=ev["type"], score=round(float(s), 3),
                                features=dict(zip(feat_names, (round(v, 3) for v in x)))))
    return kept, dropped


def post_gate_filter(
    events: list[dict],
    track: dict,
    pframes: dict[int, list],
    stride: int,
    gate_ran: bool,
    path: Path | None = None,
    *,
    mapper=None,
    spec=None,
    play_state=None,
    swing_series=None,
) -> tuple[list[dict], list[dict]]:
    """The refitted filter behind the live-play gate. No-op when the gate did not
    run (its threshold was chosen on gated events), when switched off, or
    without weights."""
    if not (POST_GATE_ENABLED and gate_ran):
        return events, []
    model = load_filter(path or POST_GATE_PATH)
    if model is None:
        return events, []
    return filter_events(
        events, track, pframes, stride, model,
        mapper=mapper, spec=spec, play_state=play_state, swing_series=swing_series,
    )
