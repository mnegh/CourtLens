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
import math
from typing import Callable

from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import clip_events, session
from courtlens.db.models import Event, Rally

QUIET_GAP_S = 2.0  # no ball & no events for this long ends a rally
MIN_RALLY_EVENTS = 1
SERVE_MARGIN_M = 1.0  # slack behind the serve line (position noise, foot room)


def serve_hits(
    rallies: list[dict], hits: list[dict], net_y: float,
    serve_min_from_net: float | None,
) -> set[int]:
    """Frames of hits that open a rally AND were struck from serve depth.

    A rally's first hit is only a serve when contact happens behind the
    sport's serve line (padel: service line; tennis: baseline) — a clip
    that starts mid-rally, or a rally split by a quiet gap, otherwise tags a
    normal shot as the serve (and its speed pollutes serve stats).

    Depth uses the HITTER'S FEET (h["feet_y"], ground plane, parallax-free)
    when the players stage provides them; the ball's homography position
    (h["court_y"]) is only a fallback — an airborne serve contact ~1 m up
    projects 1-2 m toward the net with an elevated camera, which misses
    real serves. Hits with neither (uncalibrated clip) keep the old
    first-hit rule.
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
        depth_y = first.get("feet_y")
        if depth_y is None:
            depth_y = first.get("court_y")
        if serve_min_from_net is not None and depth_y is not None:
            if abs(depth_y - net_y) < serve_min_from_net - SERVE_MARGIN_M:
                continue  # struck mid-court: rally opened mid-play, no serve
        frames.add(first["frame"])
    return frames


def hitter_feet(
    frame: int, pid: str | None, side: str | None, pframes: dict,
    stride: int, points: list, net_y: float,
) -> list | None:
    """Court [x, y] of the hitter's feet at (or nearest to) the hit frame.

    Prefers the detection carrying the hit's persistent pid; otherwise any
    detection on the attributed side; otherwise all detections — ranked by
    pixel distance to the ball (the same rule hit attribution used)."""
    for df in sorted(range(-stride, stride + 1), key=abs):
        ps = pframes.get(frame + df)
        if not ps:
            continue
        cand = [p for p in ps if pid and p.get("pid") == pid]
        if not cand and side in ("near", "far"):
            cand = [
                p for p in ps if p.get("feet_court")
                and ((p["feet_court"][1] < net_y) == (side == "near"))
            ]
        if not cand:
            cand = ps
        ball = points[frame] if frame < len(points) and points[frame] else None
        best = None
        for p in cand:
            if not p.get("feet_court"):
                continue
            if ball is not None:
                bx = p["box"]
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                d = (cx - ball[0]) ** 2 + (cy - ball[1]) ** 2
            else:
                d = 0.0
            if best is None or d < best[0]:
                best = (d, p["feet_court"])
        if best is not None:
            return best[1]
    return None


BOX_MARGIN_M = 0.25  # homography noise slack on the box lines
CENTER_GRACE_M = 0.4  # near the center line the diagonal half is ambiguous
# A serve's flight to its bounce is well under this; a "first bounce" any
# later means intermediate hits went undetected and the bounce belongs to
# a different shot — no call rather than a wrong one.
SERVE_FLIGHT_MAX_S = 2.0
# The padel serve bounces the ball at the server's feet before the strike;
# with detected hit frames often a few frames early, that feed bounce lands
# AFTER the hit in the event stream — a bounce this close to the server
# this soon is the feed, not the serve's landing. Skip it.
SERVE_FEED_MAX_S = 0.6
SERVE_FEED_RADIUS_M = 3.0
# A "bounce" whose court position is beyond the court by more than this is
# an airborne kink misread (parallax), not a floor contact — no call.
BOUNCE_SANE_M = 1.5
# A padel serve must bounce before the receiver may touch it, so a "hit"
# sooner than this after the serve cannot be the return — it is a
# duplicate/junk echo of the serve contact. Measured on the GT matches
# (task #70): such echoes truncated 18 serve windows whose landing bounce
# WAS detected a few frames past the echo.
SERVE_MIN_RETURN_S = 0.6


def serve_box_call(
    serve_frame: int, feet: list | None, events: list[dict],
    net_y: float, box_from_net: float, box_x: tuple | None,
    fps: float = 30.0,
) -> bool | None:
    """Did the serve's first bounce land in the opposite service box?

    events: ordered [{frame, type, court_x, court_y}]. The call uses the
    first floor bounce after the serve and before the next hit (a return
    means the bounce was missed by detection — no call). Never
    authoritative (single camera): None whenever the bounce, its court
    coords, or the server's position is missing.
    """
    if feet is None or not box_from_net:
        return None
    nxt = next((ev["frame"] for ev in events
                if ev["frame"] > serve_frame + SERVE_MIN_RETURN_S * fps
                and ev["type"] == "hit"), None)
    hx, hy = feet
    bounce = None
    for ev in events:
        if ev["frame"] <= serve_frame or ev["type"] != "floor_bounce":
            continue
        if nxt is not None and ev["frame"] >= nxt:
            break
        if (
            ev.get("court_x") is not None
            and ev["frame"] - serve_frame <= SERVE_FEED_MAX_S * fps
            and (ev["court_y"] - net_y) * (hy - net_y) > 0
            and math.hypot(ev["court_x"] - hx, ev["court_y"] - hy)
            <= SERVE_FEED_RADIUS_M
        ):
            continue  # the server's own feed bounce, not the serve's landing
        bounce = ev
        break
    if bounce is None or bounce.get("court_x") is None or bounce.get("court_y") is None:
        return None
    if bounce["frame"] - serve_frame > SERVE_FLIGHT_MAX_S * fps:
        return None
    bx, by = bounce["court_x"], bounce["court_y"]
    if not -BOUNCE_SANE_M <= by <= 2 * net_y + BOUNCE_SANE_M:
        return None  # airborne kink misread as a bounce — position is garbage
    if box_x is not None and not (
        box_x[0] - 2 * BOUNCE_SANE_M <= bx <= box_x[1] + 2 * BOUNCE_SANE_M
    ):
        # laterally impossible for a ball in play (outside the court walls
        # by meters): parallax garbage, not an out-wide serve -> no call
        return None
    # opposite side of the net
    if (by - net_y) * (hy - net_y) >= 0:
        return False
    # between the net and the service line
    if abs(by - net_y) > box_from_net + BOX_MARGIN_M:
        return False
    # inside the box sidelines
    if box_x is not None and not (
        box_x[0] - BOX_MARGIN_M <= bx <= box_x[1] + BOX_MARGIN_M
    ):
        return False
    # diagonally opposite half (grace near the center line, where both the
    # bounce call and the server's half are ambiguous)
    cx = (box_x[0] + box_x[1]) / 2 if box_x is not None else None
    if cx is not None:
        if abs(bx - cx) > CENTER_GRACE_M and abs(hx - cx) > CENTER_GRACE_M \
                and (bx - cx) * (hx - cx) > 0:
            return False
    return True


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

    # Double bounce: two floor bounces on the same side with no hit
    # between (wall touches don't reset it — floor-glass-floor unreturned
    # is still a double bounce) = that side failed to return. Graded on
    # the GT matches (task #69): 9/15 game majorities vs 6/15 for the
    # last-bounce rule alone; the last such occurrence in the rally wins.
    suggested = None
    prev_side = None
    floor_bounces = [ev for ev in evs if ev["type"] == "floor_bounce"
                     and ev.get("court_y") is not None]
    for ev in evs:
        if ev["type"] == "hit":
            prev_side = None
        elif ev["type"] == "floor_bounce" and ev.get("court_y") is not None:
            side = "far" if ev["court_y"] > net_y else "near"
            if prev_side == side:
                suggested = {"near": "far", "far": "near"}[side]
            prev_side = side
    if suggested is None and floor_bounces:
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
            {"frame": ev.frame, "type": ev.type,
             "court_x": ev.court_x, "court_y": ev.court_y}
            for ev in s.exec(
                clip_events(clip_id)
            )
        ]
    net_y = 10.0
    serve_min = None
    box_from_net, box_x = 0.0, None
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
            box_from_net = spec.service_box_from_net
            box_x = spec.service_box_x
    on_progress(0.3)
    new = segment(track["points"], evs, track["fps"], net_y)

    with session() as s:
        old = list(s.exec(select(Rally).where(Rally.clip_id == clip_id)))
        # preserve manual winners when the rally span still roughly matches
        manual: list[tuple[int, int, str | None]] = [
            (r.start_frame, r.end_frame, r.winner)
            for r in old
            if r.winner_source == "manual"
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

    # Serve = first hit of each rally struck from serve depth (hitter feet
    # preferred over the parallax-prone airborne ball position)
    from courtlens.db.models import Shot

    pframes: dict = {}
    stride = 3
    players_file = cdir / "players.json"
    if players_file.exists():
        pdata = json.loads(players_file.read_text())
        pframes = {int(k): v for k, v in pdata["frames"].items()}
        stride = pdata.get("stride", 3)

    with session() as s:
        hits = []
        for ev in s.exec(
            clip_events(clip_id).where(Event.type == "hit")
        ):
            feet = hitter_feet(
                ev.frame, ev.player_id, ev.player, pframes, stride,
                track["points"], net_y,
            )
            hits.append({
                "frame": ev.frame,
                "court_y": ev.court_y,
                "feet": feet,
                "feet_y": feet[1] if feet else None,
            })
        serve_frames = serve_hits(new, hits, net_y, serve_min)
        feet_by_frame = {h["frame"]: h["feet"] for h in hits}
        n_in_box = 0
        for shot in s.exec(select(Shot).where(Shot.clip_id == clip_id)):
            shot.is_serve = shot.hit_frame in serve_frames
            shot.serve_in_box = (
                serve_box_call(
                    shot.hit_frame, feet_by_frame.get(shot.hit_frame),
                    evs, net_y, box_from_net, box_x, track["fps"],
                )
                if shot.is_serve else None
            )
            n_in_box += bool(shot.serve_in_box)
            s.add(shot)
        from courtlens.db.models import Clip
        clip = s.get(Clip, clip_id)
        if clip is not None:
            clip.analytics_stale = False
            s.add(clip)
        s.commit()
    on_progress(1.0)
    print(f"[segment_rallies] {clip_id}: {len(new)} rallies, "
          f"{len(serve_frames)} serves ({n_in_box} in box)")
    return {}
