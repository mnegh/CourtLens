"""Infer service starts from observed preparation, contact and departure."""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def service_sequences(events, track, pframes, stride, net_y, serve_depth, *,
                      release_lookback_s=.32):
    """Classify existing hits; never create a hit or join ball identities.

    Require the same player's hand near the start of a vertical drop, a low
    point followed by a rebound arc, a low racket contact behind the service
    line, and sustained departure. A short tracking gap around the drop is
    permitted only with spatially consistent observations on both sides. Its
    bracket is audited; it is not converted into an exact bounce event.
    """
    if serve_depth is None:
        return []
    points = track.get('points_raw') or track['points']
    observed = track.get('accepted', [False]*len(points))
    fps = track['fps']
    spans = observation_spans(track, len(points))
    result = []

    def real(frame):
        return 0 <= frame < len(points) and observed[frame] and points[frame] is not None

    def same_player(frame, pid):
        matches = [p for p in nearby_players(pframes, frame, stride)
                   if p.get('pid') == pid and p.get('conf', 0) >= .7]
        return matches[0] if len(matches) == 1 else None

    for event in events:
        frame = event['frame']
        if event['type'] != 'hit' or not real(frame):
            continue
        span = next(((a,b) for a,b in spans if a <= frame <= b), None)
        if span is None:
            continue
        ranked = []
        for player in nearby_players(pframes, frame, stride):
            box = player['box']; height = box[3]-box[1]
            feet = player.get('feet_court')
            distance = racket_distance(points[frame], player)
            if (height <= 0 or not feet or abs(feet[1]-net_y) < serve_depth
                    or distance is None or distance > .3 or not player.get('pid')
                    or player.get('conf', 0) < .7):
                continue
            if box[1]+.35*height <= points[frame][1] <= box[1]+.8*height:
                ranked.append((distance, player))
        if not ranked:
            continue
        _, player = min(ranked, key=lambda item: item[0])
        height = player['box'][3]-player['box'][1]
        pid = player['pid']
        departure = list(range(frame+round(.2*fps), frame+round(.4*fps)+1))
        separated = []
        for g in departure:
            if g > span[1] or not real(g):
                continue
            current = same_player(g, pid)
            distance = racket_distance(points[g], current) if current else None
            if distance is not None:
                separated.append((g, distance))
        if (len(separated) < max(3, .8*len(departure))
                or min(d for _,d in separated) < .4):
            continue
        # A tracking gap can hide a switch from a held ball to a distant
        # static object. With missing early flight observations, require
        # continued target motion after the gap, not just wrist separation.
        # Fully observed departures can slow in projection near a net/bounce.
        early_flight = range(frame+1, frame+round(.2*fps)+1)
        launch_gap = any(not real(g) for g in early_flight)
        departure_motion = float(np.linalg.norm(
            np.asarray(points[separated[-1][0]])-points[separated[0][0]])) / height
        if launch_gap and departure_motion < .05:
            continue
        for low in range(max(0, frame-round(.8*fps)), frame-round(.12*fps)+1):
            if not real(low):
                continue
            drop_span = next(((s,e) for s,e in spans if s <= low <= e), None)
            if drop_span is None:
                continue
            rebound = [g for g in range(max(span[0], low+1), frame) if real(g)]
            if len(rebound) < 3:
                continue
            apex = min(range(len(rebound)), key=lambda i: points[rebound[i]][1])
            rising = rebound[:apex+1]
            if len(rising) < 3:
                continue
            rise = np.asarray(points[rising[-1]])-points[rising[0]]
            if rise[1] >= -.03*height or abs(rise[0]) > .8*abs(rise[1]):
                continue
            # A server may strike after the rebound's apex. Preserve that
            # observed arc rather than requiring upward motion at impact.
            descending = list(range(low-max(3, round(.12*fps)), low+1))
            if descending[0] < drop_span[0] or not all(real(g) for g in descending):
                continue
            xy = np.asarray([points[g] for g in descending])
            delta = xy[-1]-xy[0]
            if (delta[1] < .12*height or abs(delta[0]) > .6*delta[1]
                    or np.any(np.diff(xy[:,1]) < -.01*height)
                    or points[low][1] < points[frame][1]+.15*height
                    or abs(points[low][0]-points[rising[0]][0]) > .2*height):
                continue
            if any(descending[0] < c <= frame for c in track.get('break_frames', [])):
                continue
            releases = []
            for g in range(max(drop_span[0], low-round(release_lookback_s*fps)), descending[0]+1):
                if not real(g):
                    continue
                current = same_player(g, pid)
                distance = racket_distance(points[g], current) if current else None
                if distance is not None and distance <= .15:
                    releases.append(g)
            if len(releases) < 2:
                continue
            following = [g for g in range(low+1, min(frame, low+round(.28*fps))+1) if real(g)]
            if (not following or points[following[0]][1] >= points[low][1]
                    or np.linalg.norm(np.asarray(points[following[0]])-points[low]) > .5*height):
                continue
            # Only an existing floor event can be excluded as a feed bounce.
            # A missing tracked vertex remains a bracket, not an invented event.
            floor = next((e['frame'] for e in events if e['type'] == 'floor_bounce'
                          and abs(e['frame']-low) <= max(1, round(.04*fps))), None)
            result.append(dict(frame=frame, player_id=pid, source='inferred',
                reason='hand_release_drop_rise_and_racket_departure',
                feed_bounce_frame=floor, drop_interval=[low, following[0]],
                release_frames=releases, descending_frames=descending,
                rising_frames=rising, observed_launch_frames=[g for g,_ in separated],
                departure_motion_body_heights=departure_motion,
                early_launch_gap=launch_gap,
                start_frame=frame, end_frame=frame))
            break
    return result
