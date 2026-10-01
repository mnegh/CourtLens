"""Observed cross-court departure evidence for a handling chain's final hit."""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.trajectory import observation_spans


def observed_opponent_departure(event, next_hit, track, pframes, stride, net_y):
    """Keep an existing hit when its ball leaves for the opposite player region.

    This does not infer a receiver contact or create a new hit. A continuous
    observed path must leave the attributed player and approach a player across
    the net in multiple poses. Missing evidence leaves handling unchanged.
    """
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    frame, pid = event['frame'], event.get('player_id')
    if accepted is None or not pid or not 0 <= frame < len(points):
        return None
    if not accepted[frame] or points[frame] is None or not np.isfinite(points[frame]).all():
        return None
    span = next(((a, b) for a, b in observation_spans(track, len(points))
                 if a <= frame <= b), None)
    if span is None:
        return None
    fps, scale = track['fps'], track['width']/1920.

    def pose_at(f):
        choices = [g for g in range(max(span[0], f-stride), min(span[1], f+stride)+1)
                   if pframes.get(g)]
        return min(choices, key=lambda g: (abs(g-f), g)) if choices else None

    def usable(player):
        feet = player.get('feet_court')
        return (player.get('pid') and player.get('conf', 0) >= .7
                and player['box'][3] > player['box'][1]
                and feet is not None and len(feet) == 2 and np.isfinite(feet).all())

    contact_pose = pose_at(frame)
    source = [p for p in pframes.get(contact_pose, []) if p.get('pid') == pid and usable(p)]
    if len(source) != 1:
        return None
    source = source[0]
    distance = racket_distance(points[frame], source)
    source_side = source['feet_court'][1]-net_y
    height = source['box'][3]-source['box'][1]
    if distance is None or not np.isfinite(distance) or distance > .6 or abs(source_side) < .5:
        return None
    first = frame+max(2, round(.08*fps))
    limit = min(span[1], next_hit, frame+round(.8*fps))
    count = max(5, round(.2*fps))
    arrival_count = max(3, round(.12*fps))
    fit_frames = list(range(first, first+count))
    if fit_frames[-1] > limit or not all(accepted[f] and points[f] is not None for f in fit_frames):
        return None
    launch_xy = np.asarray([points[f] for f in fit_frames], float)
    if not np.isfinite(launch_xy).all():
        return None
    t = (np.asarray(fit_frames)-first)/fps
    design = np.column_stack([np.ones(len(t)), t, t*t])
    fit = design@np.linalg.lstsq(design, launch_xy, rcond=None)[0]
    errors = np.linalg.norm(launch_xy-fit, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms > 2*scale or errors.max() > 4*scale:
        return None
    for end in range(first+count-1, limit+1):
        support = list(range(first, end+1))
        if not all(accepted[f] and points[f] is not None for f in support):
            break  # never bridge a gap to a later, possibly different object
        xy = np.asarray([points[f] for f in support], float)
        if not np.isfinite(xy).all() or np.linalg.norm(xy[-1]-xy[0]) < .5*height:
            continue
        # Fit only the departure. An opponent can redirect the ball on arrival;
        # requiring one polynomial through that encounter would erase the very
        # transfer this guard is checking. The remaining observed path must stay
        # in one identity and respect the existing image-speed association bound.
        if np.linalg.norm(np.diff(xy, axis=0), axis=1).max() > 2400*scale/fps:
            break
        arrival = []
        for f in range(end-arrival_count+1, end+1):
            pose = pose_at(f)
            players = [p for p in pframes.get(pose, []) if usable(p)]
            same = [p for p in players if p['pid'] == pid]
            if len(same) != 1:
                break
            departure = racket_distance(points[f], same[0])
            if departure is None or not np.isfinite(departure) or departure < 1.:
                break
            receivers = []
            for player in players:
                side = player['feet_court'][1]-net_y
                if player['pid'] == pid or side*source_side >= 0 or abs(side) < .5:
                    continue
                reach = racket_distance(points[f], player)
                if reach is not None and reach <= .6:
                    receivers.append((reach, player['pid']))
            if len(receivers) != 1:
                break
            reach, receiver = receivers[0]
            arrival.append(dict(frame=f, pose_frame=pose, receiver_id=receiver,
                                departure_distance=departure, receiver_distance=reach))
        if (len(arrival) != arrival_count or len({r['pose_frame'] for r in arrival}) < 2
                or len({r['receiver_id'] for r in arrival}) != 1):
            continue
        return dict(frame=frame, player_id=pid, receiver_id=arrival[0]['receiver_id'],
                    reason='observed_departure_toward_opposite_player', source='inferred',
                    observed_frames=support, fit_frames=fit_frames, contact_pose_frame=contact_pose,
                    contact_wrist_distance=distance, arrival=arrival,
                    fit_rms_px=rms, fit_max_px=float(errors.max()))
    return None
