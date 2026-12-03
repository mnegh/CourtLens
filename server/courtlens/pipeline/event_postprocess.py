"""Last clean-up of padel auto events, after the live-play gate and post-gate filter.

hit_nms: two labelled hits are almost never < 0.5 s apart (3 of 124 train gaps),
    but the pipeline often emits a second `hit` next to a real one (bounce or
    racket kink re-detected, swing proposal beside a ball event). Keep the most
    confident `hit` within +-HIT_NMS_S.
retype_bounces: 13 of 67 matched train hits came out as `floor_bounce`. A
    `floor_bounce` with the stored-pose swing score p_swing >= RETYPE_SWING_P
    within +-RETYPE_WINDOW_S becomes a `hit` attributed to the swinging player.

Train venues, every stage out-of-fold (pipeline_levers.py,
the unseen-venue benchmark notes 2026-12-03): F1 0.529 -> 0.541 (P 0.559 -> 0.604,
R 0.502 -> 0.489); hits typed `hit` 49/64 -> 61/64, bounces 42/46 -> 36/46.
NMS runs before the retype (the other order drops retyped real bounces).

Unseen test venues, scored once (2026-12-03, 32 windows, run trk/v3_shipped__post_on):
F1 0.452 -> 0.454 (window bootstrap dF1 +0.002 [-0.015, +0.018]; P +0.017, R -0.019)
and type accuracy 0.887 -> 0.857 (6 of 32 true bounces retyped as hits). Neither
step generalised, so both are OFF; the shipped event list is unchanged.
"""
import numpy as np

HIT_NMS_ENABLED = False
HIT_NMS_S = 0.5
RETYPE_ENABLED = False
RETYPE_SWING_P = 0.8
RETYPE_WINDOW_S = 0.1


def hit_nms(events: list[dict], fps: float, window_s: float = HIT_NMS_S) -> tuple[list[dict], list[dict]]:
    """Drop every `hit` within +-window_s of a more confident kept `hit`. Returns (kept, dropped)."""
    keep: list[dict] = []
    dropped: list[dict] = []
    for ev in sorted(events, key=lambda e: -float(e.get("confidence") or 0.0)):
        if ev["type"] == "hit" and any(k["type"] == "hit" and abs(k["frame"] - ev["frame"]) <= window_s * fps
                                       for k in keep):
            dropped.append(ev)
            continue
        keep.append(ev)
    return sorted(keep, key=lambda e: e["frame"]), sorted(dropped, key=lambda e: e["frame"])


def retype_bounces(events: list[dict], series, fps: float, p_min: float = RETYPE_SWING_P,
                   window_s: float = RETYPE_WINDOW_S) -> tuple[list[dict], list[dict]]:
    """`floor_bounce` -> `hit` where a player swings (p_swing >= p_min within +-window_s).

    series = (frames, p_swing, pid) from swing_hits.swing_series. Returns (events, audit)."""
    if series is None:
        return events, []
    frames, p, who = series
    fr = np.asarray(frames)
    p = np.asarray(p)
    out, audit = [], []
    for ev in events:
        if ev["type"] == "floor_bounce":
            m = np.flatnonzero(np.abs(fr - ev["frame"]) <= window_s * fps)
            if len(m) and p[m].max() >= p_min:
                i = int(m[np.argmax(p[m])])
                pid = who[i]
                new = dict(ev, type="hit")
                if pid:
                    new["player_id"] = pid
                    side = pid.split("_")[0]
                    new["player"] = side if side in ("near", "far") else ev.get("player")
                audit.append(dict(frame=ev["frame"], p_swing=round(float(p[i]), 3), player_id=pid))
                ev = new
        out.append(ev)
    return out, audit
