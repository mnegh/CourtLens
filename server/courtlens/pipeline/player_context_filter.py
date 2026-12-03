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


def load_filter(path: Path | None = None) -> dict | None:
    path = path or FILTER_PATH
    if not path.exists():
        return None
    model = json.loads(path.read_text())
    if tuple(model["features"]) != FEATURES:
        raise ValueError(f"{path}: feature list {model['features']} does not match {FEATURES}")
    return model


def scores(model: dict, X) -> np.ndarray:
    X = (np.asarray(X, float).reshape(-1, len(FEATURES)) - model["mean"]) / model["scale"]
    return 1.0 / (1.0 + np.exp(-(X @ np.asarray(model["coef"]) + model["intercept"])))


def filter_events(events: list[dict], track: dict, pframes: dict[int, list], stride: int,
                  model: dict, protected: set[int] = frozenset()) -> tuple[list[dict], list[dict]]:
    """Drop events scoring below the model threshold; returns (kept, audit of dropped).

    `protected` frames (e.g. reviewed events) are never dropped.
    """
    if not events:
        return events, []
    boxes_at = boxes_lookup(pframes, stride)
    frames = [ev["frame"] for ev in events]
    X = [event_features(ev, track["points"], track["fps"], track["width"], boxes_at, frames)
         for ev in events]
    p = scores(model, X)
    kept, dropped = [], []
    for ev, s, x in zip(events, p, X):
        if s >= model["threshold"] or ev["frame"] in protected:
            kept.append(ev)
        else:
            dropped.append(dict(frame=ev["frame"], type=ev["type"], score=round(float(s), 3),
                                features=dict(zip(FEATURES, (round(v, 3) for v in x)))))
    return kept, dropped


def post_gate_filter(events: list[dict], track: dict, pframes: dict[int, list], stride: int,
                     gate_ran: bool, path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """The refitted filter behind the live-play gate. No-op when the gate did not
    run (its threshold was chosen on gated events), when switched off, or
    without weights."""
    if not (POST_GATE_ENABLED and gate_ran):
        return events, []
    model = load_filter(path or POST_GATE_PATH)
    if model is None:
        return events, []
    return filter_events(events, track, pframes, stride, model)
