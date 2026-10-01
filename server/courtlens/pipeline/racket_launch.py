"""Recover observed low racket launches missed by the event classifier."""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def recover_racket_launches(events, track, pframes, stride, net_y, serve_depth):
    """Require a local impulse at a wrist and sustained departure from it.

    This is a conservative contact recovery, not a serve classifier: a low
    back-court launch can also be a groundstroke. All motion support must be
    observed within one identity and edit span. Never insert fitted positions
    into the ball track or derive physical speed from these image-space fits.
    """
    if serve_depth is None:
        return [], []
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted', [False]*len(points))
    fps, width = track['fps'], track['width']
    radius = max(3, round(.12*fps))
    t = np.arange(-radius, radius+1)/fps
    smooth = np.column_stack([np.ones(len(t)), t, t*t])
    design = np.column_stack([smooth, np.maximum(t, 0), np.maximum(t, 0)**2])
    inverse, smooth_inverse = np.linalg.pinv(design), np.linalg.pinv(smooth)
    proposals, audit = [], []
    scale = width/1920.
    separation = int(.16*fps)
    occupied = {g for e in events for g in range(
        e['frame']-separation, e['frame']+separation+1)}
    for first, last in observation_spans(track, len(points)):
        for frame in range(first+radius, last-radius+1):
            if frame in occupied:
                continue  # an existing contact owns this neighborhood
            support = list(range(frame-radius, frame+radius+1))
            if not all(accepted[g] and points[g] is not None for g in support):
                continue
            xy = np.asarray([points[g] for g in support])
            coef = inverse@xy
            incoming, outgoing = coef[1], coef[1]+coef[3]
            ni, no = np.linalg.norm(incoming), np.linalg.norm(outgoing)
            delta = xy[radius]-xy[0]
            # A rising, mostly vertical preparation followed by acceleration.
            # Use observed displacement for direction near the arc's apex.
            if (delta[1] >= 0 or abs(delta[0]) > .7*abs(delta[1])
                    or no < width*.3 or no < 1.8*ni
                    or np.linalg.norm(coef[3]) < width*.25):
                continue
            rms = float(np.sqrt(np.mean(np.sum((design@coef-xy)**2, axis=1))))
            smooth_rms = float(np.sqrt(np.mean(np.sum(
                (smooth@smooth_inverse@xy-xy)**2, axis=1))))
            if rms > 2*scale or smooth_rms < max(4*rms, 3*scale):
                continue
            ranked = []
            for player in nearby_players(pframes, frame, stride):
                box = player['box']; height = box[3]-box[1]
                feet = player.get('feet_court')
                distance = racket_distance(points[frame], player)
                if (player.get('conf', 0) < .7 or height <= 0 or not feet
                        or abs(feet[1]-net_y) < serve_depth-1.
                        or distance is None or distance > .25
                        or not player.get('pid')):
                    continue
                if box[1]+.35*height <= points[frame][1] <= box[1]+.8*height:
                    ranked.append((distance, player))
            if not ranked:
                continue
            distance, player = min(ranked, key=lambda item: item[0])
            departure = list(range(frame+round(.2*fps), frame+round(.4*fps)+1))
            separated = []
            for g in departure:
                if g > last or not accepted[g] or points[g] is None:
                    continue
                same = [p for p in nearby_players(pframes, g, stride)
                        if p.get('pid') == player['pid'] and p.get('conf', 0) >= .7]
                if len(same) != 1:
                    continue
                d = racket_distance(points[g], same[0])
                if d is not None:
                    separated.append((g, d))
            if (len(separated) < max(3, .8*len(departure))
                    or min(d for _, d in separated) < .4):
                continue
            proposals.append(dict(frame=frame, type='hit', confidence=.55,
                player='near' if player['feet_court'][1] < net_y else 'far',
                player_id=player['pid']))
            occupied.update(range(frame-separation, frame+separation+1))
            audit.append(dict(frame=frame, reason='observed_wrist_impulse_and_departure',
                source='inferred', player_id=player['pid'], observed_frames=support,
                departure_frames=[g for g, _ in separated], wrist_distance=distance,
                departure_wrist_distances=[d for _, d in separated],
                impulse_fit_rms_px=rms, smooth_fit_rms_px=smooth_rms))
    return proposals, audit
