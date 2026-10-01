"""Aggregated per-clip analytics: shots, serves, bounce zones, movement."""

import json

from fastapi import APIRouter, HTTPException
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.spec import get_spec
from courtlens.db import clip_events, session
from courtlens.db.models import Calibration, Clip, Event, Shot

router = APIRouter(prefix="/api", tags=["stats"])

ZONE_DEPTHS = ("short", "mid", "deep")  # thirds of each half, from the net out
ZONE_LANES = ("left", "center", "right")


def _zone(spec, x: float, y: float) -> dict:
    """Bounce zone: which half, depth third (from the net), and lane."""
    half = "near" if y < spec.length / 2 else "far"
    dist_from_net = abs(y - spec.length / 2)
    third = spec.length / 2 / 3
    depth = ZONE_DEPTHS[min(int(dist_from_net / third), 2)]
    lane = ZONE_LANES[min(max(int(x / (spec.width / 3)), 0), 2)]
    return {"half": half, "depth": depth, "lane": lane}


MAX_BOUNCE_GAP_S = 3.0  # a bounce further than this after the hit isn't its landing


def _placement(events: list[Event], spec, fps: float) -> dict | None:
    """Per-hitter landing grid from each shot's FIRST floor bounce.

    Walks events in frame order: a floor bounce is attributed to the most
    recent hit (one landing per shot — later bounces of the same flight are
    the ball dying, not placement). Keys: "depth/lane" via _zone, on
    whichever half the ball landed; "own_half" counts landings on the
    hitter's own side (faults, net clips, padel back-glass returns).
    """
    sides: dict[str, dict] = {}
    players: dict[str, dict] = {}
    last_hit: Event | None = None
    consumed = True
    for ev in sorted(events, key=lambda e: e.frame):
        if ev.type == "hit":
            last_hit = ev
            consumed = False
            continue
        if ev.type != "floor_bounce" or consumed or last_hit is None:
            continue
        if ev.court_x is None or last_hit.player is None:
            continue
        if (ev.frame - last_hit.frame) / fps > MAX_BOUNCE_GAP_S:
            continue
        consumed = True
        z = _zone(spec, ev.court_x, ev.court_y)
        own = z["half"] == last_hit.player
        key = "own_half" if own else f"{z['depth']}/{z['lane']}"
        for store, who in (
            (sides, last_hit.player),
            (players, last_hit.player_id),
        ):
            if who is None:
                continue
            d = store.setdefault(who, {"total": 0})
            d[key] = d.get(key, 0) + 1
            d["total"] += 1
    if not sides:
        return None
    return {"sides": sides, "players": players or None}


def _speed_summary(shots: list[Shot]) -> dict:
    speeds = [s.speed_kmh for s in shots if s.speed_kmh]
    speeds3d = [s.speed_kmh_3d for s in shots if s.speed_kmh_3d]
    out = {"count": len(shots)}
    if speeds:
        out["avg_kmh"] = round(sum(speeds) / len(speeds), 1)
        out["max_kmh"] = round(max(speeds), 1)
    if speeds3d:
        out["avg_kmh_3d"] = round(sum(speeds3d) / len(speeds3d), 1)
        out["max_kmh_3d"] = round(max(speeds3d), 1)
    clear = [s.net_clearance_m for s in shots if s.net_clearance_m is not None]
    if clear:
        out["avg_net_clearance_m"] = round(sum(clear) / len(clear), 2)
    return out


@router.get("/clips/{clip_id}/stats")
def clip_stats(clip_id: str) -> dict:
    with session() as s:
        current_clip = s.get(Clip, clip_id)
        if current_clip is not None and current_clip.analytics_stale:
            raise HTTPException(409, "analysis is being rebuilt")
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
        events = list(s.exec(clip_events(clip_id)))
        clip = s.get(Clip, clip_id)
    if cal is None:
        raise HTTPException(409, "calibrate the clip first")
    spec = get_spec(cal.sport)
    bounces = [ev for ev in events if ev.type == "floor_bounce"]

    zones: dict[str, int] = {}
    out_calls = {"in": 0, "alley": 0, "out": 0}
    eps = 0.05
    for b in bounces:
        if b.court_x is None:
            continue
        x, y = b.court_x, b.court_y
        if spec.sport == "tennis":
            if x < -eps or x > spec.width + eps or y < -eps or y > spec.length + eps:
                out_calls["out"] += 1
                continue
            if x < 1.372 - eps or x > spec.width - 1.372 + eps:
                out_calls["alley"] += 1
            else:
                out_calls["in"] += 1
        z = _zone(spec, x, y)
        key = f"{z['half']}/{z['depth']}/{z['lane']}"
        zones[key] = zones.get(key, 0) + 1

    serves = [sh for sh in shots if sh.is_serve]
    serve_summary = _speed_summary(serves)
    box_calls = [sh.serve_in_box for sh in serves if sh.serve_in_box is not None]
    if box_calls:
        serve_summary["in_box"] = sum(box_calls)
        serve_summary["box_calls"] = len(box_calls)
    by_player = {
        side: _speed_summary([sh for sh in shots if sh.player == side])
        for side in ("near", "far")
    }

    # per-identity breakdown (near_a/... from detect_players tracking);
    # older clips have no player_id on shots -> None
    by_player_id = None
    pids = sorted({sh.player_id for sh in shots if sh.player_id})
    if pids:
        by_player_id = {}
        for pid in pids:
            ps = [sh for sh in shots if sh.player_id == pid]
            d = _speed_summary(ps)
            strokes: dict[str, int] = {}
            for sh in ps:
                if sh.stroke and sh.stroke != "unknown":
                    strokes[sh.stroke] = strokes.get(sh.stroke, 0) + 1
            if strokes:
                d["strokes"] = strokes
            by_player_id[pid] = d

    movement = None
    pfile = clip_dir(clip_id) / "players.json"
    if pfile.exists():
        movement = json.loads(pfile.read_text())["stats"]

    return {
        "sport": spec.sport,
        "shots": _speed_summary(shots),
        "serves": serve_summary,
        "by_player": by_player,
        "by_player_id": by_player_id,
        "bounce_zones": zones,
        "placement": _placement(events, spec, clip.fps or 30.0),
        "line_calls": out_calls if spec.sport == "tennis" else None,
        "movement": movement,
    }
