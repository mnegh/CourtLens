"""segment_rallies stage: group ball activity + events into rallies.

A rally is a maximal span of ball activity: it opens with the first event (or
sustained ball presence) after a quiet gap and closes at the last event before
the next quiet gap.

Winner suggestion is deliberately weak (single camera cannot judge double
bounces or line calls): the side where the ball's LAST floor bounce landed
loses the point. Confidence is low; the score editor UI is the real mechanism
— suggestions are just a head start. Auto rallies are replaced on re-run;
manually set winners are preserved by matching rally spans.
"""

import json
from typing import Callable

from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import session
from courtlens.db.models import Event, Rally

QUIET_GAP_S = 2.0  # no ball & no events for this long ends a rally
MIN_RALLY_EVENTS = 1
SERVE_MARGIN_M = 1.0  # slack behind the serve line (position noise, foot room)


def serve_hits(
    rallies: list[dict], hits: list[dict], net_y: float,
    serve_min_from_net: float | None,
) -> set[int]:
    """Frames of hits that open a rally AND were struck from serve depth.

    A rally's first hit is only a serve when the ball at contact sits behind
    the sport's serve line (padel: service line; tennis: baseline) — a clip
    that starts mid-rally, or a rally split by a quiet gap, otherwise tags a
    normal shot as the serve (and its speed pollutes serve stats). Hits
    without court coords (uncalibrated clip) keep the old first-hit rule.
    """
    frames = set()
    for rd in rallies:
        first = next(
            (h for h in hits
             if rd["start_frame"] <= h["frame"] <= rd["end_frame"]),
            None,
        )
        if first is None:
            continue
        if serve_min_from_net is not None and first.get("court_y") is not None:
            if abs(first["court_y"] - net_y) < serve_min_from_net - SERVE_MARGIN_M:
                continue  # struck mid-court: rally opened mid-play, no serve
        frames.add(first["frame"])
    return frames


def segment(
    points: list, events: list[dict], fps: float, net_y: float = 10.0
) -> list[dict]:
    """events: [{frame, type, court_y?}] sorted. Returns rally dicts."""
    if not events:
        return []
    gap_frames = int(QUIET_GAP_S * fps)

    # Activity mask from ball presence, used to extend rally bounds
    rallies: list[dict] = []
    cur: list[dict] = [events[0]]
    for ev in events[1:]:
        if ev["frame"] - cur[-1]["frame"] > gap_frames:
            rallies.append(_close(cur, points, fps, net_y))
            cur = [ev]
        else:
            cur.append(ev)
    rallies.append(_close(cur, points, fps, net_y))
    return [r for r in rallies if r is not None]


def _close(evs: list[dict], points: list, fps: float, net_y: float) -> dict | None:
    if len(evs) < MIN_RALLY_EVENTS:
        return None
    start, end = evs[0]["frame"], evs[-1]["frame"]
    # extend to surrounding ball presence (half a second margin)
    margin = int(0.5 * fps)
    s = start
    while s > 0 and start - s < margin and s - 1 < len(points) and points[max(s - 1, 0)]:
        s -= 1
    e = end
    while e + 1 < len(points) and e - end < margin and points[e + 1]:
        e += 1

    suggested = None
    floor_bounces = [ev for ev in evs if ev["type"] == "floor_bounce"
                     and ev.get("court_y") is not None]
    if floor_bounces:
        last = floor_bounces[-1]
        # ball died on this side -> that side lost
        suggested = "far" if last["court_y"] > net_y else "near"
        suggested = {"near": "far", "far": "near"}[suggested]

    return {"start_frame": s, "end_frame": e, "suggested_winner": suggested}


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    with session() as s:
        evs = [
            {"frame": ev.frame, "type": ev.type, "court_y": ev.court_y}
            for ev in s.exec(
                select(Event).where(Event.clip_id == clip_id).order_by(Event.frame)
            )
        ]
    net_y = 10.0
    serve_min = None
    with session() as s:
        from courtlens.db.models import Calibration
        from courtlens.court.spec import get_spec
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        if cal:
            spec = get_spec(cal.sport)
            net_y = spec.length / 2
            serve_min = spec.serve_min_from_net
    on_progress(0.3)
    new = segment(track["points"], evs, track["fps"], net_y)

    with session() as s:
        old = list(s.exec(select(Rally).where(Rally.clip_id == clip_id)))
        # preserve manual winners when the rally span still roughly matches
        manual: list[tuple[int, int, str]] = [
            (r.start_frame, r.end_frame, r.winner)
            for r in old
            if r.winner is not None and r.winner_source == "manual"
        ]
        for r in old:
            s.delete(r)
        for i, rd in enumerate(new):
            winner, source = rd["suggested_winner"], "auto"
            for ms, me, mw in manual:
                if abs(ms - rd["start_frame"]) < 60 and abs(me - rd["end_frame"]) < 60:
                    winner, source = mw, "manual"
                    break
            s.add(
                Rally(
                    clip_id=clip_id, index=i,
                    start_frame=rd["start_frame"], end_frame=rd["end_frame"],
                    winner=winner, winner_source=source,
                )
            )
        s.commit()

    # Serve = first hit of each rally struck from serve depth
    from courtlens.db.models import Shot

    with session() as s:
        hits = [
            {"frame": ev.frame, "court_y": ev.court_y}
            for ev in s.exec(
                select(Event).where(
                    Event.clip_id == clip_id, Event.type == "hit"
                ).order_by(Event.frame)
            )
        ]
        serve_frames = serve_hits(new, hits, net_y, serve_min)
        for shot in s.exec(select(Shot).where(Shot.clip_id == clip_id)):
            shot.is_serve = shot.hit_frame in serve_frames
            s.add(shot)
        s.commit()
    on_progress(1.0)
    print(f"[segment_rallies] {clip_id}: {len(new)} rallies, {len(serve_frames)} serves")
    return {}
