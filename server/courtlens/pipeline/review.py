"""Which events are worth a human decision.

Labelling every event on a clip is hopeless — a 12-minute padel clip
carries 3-4k of them. Confidence cannot pick the ones to look at either:
on the benchmark clips the median event confidence is 0.99 and the p10 is
0.77, i.e. the model is confidently wrong, so a lowest-confidence-first
queue reviews the wrong rows.

What does find real errors is physics. Each rule below fires on a
configuration that padel does not allow, and each one was a measured
failure before it was a rule:
  impossible_return  two hits too close together to be a real exchange —
                     the echo hits that truncated serve windows (#70)
  serve_no_bounce    a serve whose ball never touched the floor before
                     the return; the padel serve MUST bounce first (#70)
  double_bounce      two same-side floor bounces with no hit between
                     while play continues — one of them is mistyped (#69)
  bounce_off_court   a floor bounce metres outside the walls, i.e. the
                     apparent ground position of an airborne ball (#70)

The queue is deliberately small and precise: its job is to spend the
human's attention only where a decision changes a label.
"""

from courtlens.pipeline.rallies import SERVE_MIN_RETURN_S

MIN_EXCHANGE_S = 0.25  # ball out and back: nothing faster is a real return
SERVE_WINDOW_S = 2.0  # a serve's flight cannot outlast this
PLAY_CONTINUES_S = 2.0  # a hit this soon after means the rally lived on
OFF_COURT_M = 2.0  # beyond the walls by more than this = not a floor contact

REASONS = {
    "impossible_return": "two hits closer than a real exchange",
    "serve_no_bounce": "serve with no floor bounce before the return",
    "double_bounce": "two same-side bounces, no hit between, play continued",
    "bounce_off_court": "floor bounce outside the court",
}


def flag_events(events, fps: float, spec, serve_frames=()) -> list[dict]:
    """-> [{event_id, frame, type, reason, detail}] sorted by frame.

    `events` are dicts with at least id/frame/type (+ court_x/court_y);
    `serve_frames` the hit frames the pipeline called serves.
    """
    evs = sorted(events, key=lambda e: e["frame"])
    net_y = spec.length / 2
    serves = set(serve_frames)
    flags: list[dict] = []

    def flag(ev, reason: str, detail: str) -> None:
        flags.append({
            "event_id": ev.get("id"),
            "frame": ev["frame"],
            "type": ev["type"],
            "reason": reason,
            "detail": detail,
        })

    hits = [e for e in evs if e["type"] == "hit"]
    for prev, ev in zip(hits, hits[1:]):
        dt = (ev["frame"] - prev["frame"]) / fps
        if dt < MIN_EXCHANGE_S:
            flag(ev, "impossible_return",
                 f"{dt * 1000:.0f} ms after the hit at {prev['frame']}")

    for ev in hits:
        if ev["frame"] not in serves:
            continue
        # the return cannot come sooner than SERVE_MIN_RETURN_S (rallies.py)
        nxt = next(
            (e["frame"] for e in hits
             if e["frame"] > ev["frame"] + SERVE_MIN_RETURN_S * fps),
            None,
        )
        end = min(ev["frame"] + SERVE_WINDOW_S * fps,
                  nxt if nxt is not None else float("inf"))
        if not any(e["type"] == "floor_bounce" and ev["frame"] < e["frame"] < end
                   for e in evs):
            flag(ev, "serve_no_bounce",
                 "no floor bounce between the serve and the return")

    # wall touches do not reset the sequence: the ball may go floor -> wall
    # -> floor on ONE side only if nobody hit it, which is a lost point,
    # not a continuing rally
    prev_side = None
    prev_bounce = None
    for ev in evs:
        if ev["type"] == "hit":
            prev_side = prev_bounce = None
            continue
        if ev["type"] != "floor_bounce" or ev.get("court_y") is None:
            continue
        side = "far" if ev["court_y"] > net_y else "near"
        if prev_side == side:
            resumed = any(
                e["type"] == "hit"
                and ev["frame"] < e["frame"] <= ev["frame"] + PLAY_CONTINUES_S * fps
                for e in evs
            )
            if resumed:
                flag(ev, "double_bounce",
                     f"second {side}-side bounce after {prev_bounce}")
        prev_side, prev_bounce = side, ev["frame"]

    for ev in evs:
        if ev["type"] != "floor_bounce" or ev.get("court_x") is None:
            continue
        x, y = ev["court_x"], ev["court_y"]
        if not (-OFF_COURT_M <= x <= spec.width + OFF_COURT_M
                and -OFF_COURT_M <= y <= spec.length + OFF_COURT_M):
            flag(ev, "bounce_off_court", f"court position ({x:.1f}, {y:.1f})")

    flags.sort(key=lambda f: (f["frame"], f["reason"]))
    return flags
