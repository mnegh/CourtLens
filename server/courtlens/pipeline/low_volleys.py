"""Experimental low-volley evidence from player pose and an observed exchange."""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.trajectory import observation_spans


def retype_low_volleys(events, track, pframes, stride=3, net_y=10.):
    """Retype existing floor hypotheses supported by an opponent's return.

    Anatomy alone cannot distinguish a floor bounce behind a foreground player
    from a volley. Require an observed approach from an attributed opponent,
    a brief close wrist encounter above the knees, and sustained observed
    departure. This is image/context evidence, not a measured contact height.
    No observations or event timestamps are created or moved.
    """
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None or not pframes:
        return []
    fps, scale = track['fps'], track['width']/1920.
    radius = max(3, round(.12*fps))
    count = max(5, round(.2*fps))
    bounded = {**track, 'break_frames': track.get('break_frames', [])
               + track.get('identity_break_frames', [])}
    spans = observation_spans(bounded, len(points))
    ordered = sorted(events, key=lambda e: e['frame'])
    # Newly retyped hits cannot provide circular support for another proposal.
    prior_hits = [dict(e) for e in ordered if e['type'] == 'hit']
    changes = []

    def smooth(frames):
        xy = np.asarray([points[g] for g in frames], float)
        t = (np.asarray(frames)-frames[0])/fps
        design = np.column_stack([np.ones(len(t)), t, t*t])
        residual = np.linalg.norm(design@np.linalg.lstsq(design, xy, rcond=None)[0]-xy, axis=1)
        rms, maximum = float(np.sqrt(np.mean(residual**2))), float(residual.max())
        return dict(frames=frames, rms_px=rms, max_error_px=maximum) if rms <= 2*scale and maximum <= 4*scale else None

    for event in ordered:
        f = event['frame']
        if event['type'] != 'floor_bounce' or event.get('source', 'auto') != 'auto':
            continue
        outgoing = list(range(f+max(4, round(.16*fps)), f+max(4, round(.16*fps))+count))
        span = next(((a, b) for a, b in spans if a <= f-radius and outgoing[-1] <= b), None)
        if span is None:
            continue
        a, b = span

        def real(g):
            return a <= g <= b and accepted[g] and points[g] is not None and np.isfinite(points[g]).all()

        def pose_at(g):
            nearby = [j for j in range(max(a, g-stride), min(b, g+stride)+1) if pframes.get(j)]
            return min(nearby, key=lambda j: (abs(j-g), j)) if nearby else None

        def usable(p):
            box, feet = p.get('box', []), p.get('feet_court')
            return (p.get('pid') and p.get('conf', 0) >= .7 and len(box) == 4
                    and np.isfinite(box).all() and box[3] > box[1]
                    and feet is not None and len(feet) == 2 and np.isfinite(feet).all())

        if (not all(real(g) for g in range(f-radius, outgoing[-1]+1))
                or any(e is not event and f-radius <= e['frame'] <= outgoing[-1] for e in ordered)):
            continue
        point = np.asarray(points[f])
        incoming = point-np.asarray(points[f-radius])
        leaving = np.asarray(points[f+radius])-point
        if incoming[1] < 5*scale or leaving[1] > -3*scale:
            continue
        contact_pose = pose_at(f)
        candidates = []
        for p in pframes.get(contact_pose, []):
            if not usable(p):
                continue
            h = p['box'][3]-p['box'][1]
            kps = p.get('kps', [])
            if len(kps) < 17 or not all(np.isfinite(kps[j]).all() and kps[j][2] >= .7 for j in (13, 14, 15, 16)):
                continue
            wrists = [k for k in kps[9:11] if np.isfinite(k).all() and k[2] >= .7]
            if not wrists:
                continue
            distance = min(float(np.linalg.norm(point-k[:2])/h) for k in wrists)
            knee = (min(kps[13][1], kps[14][1])-point[1])/h
            ankle = (min(kps[15][1], kps[16][1])-point[1])/h
            if distance <= .18 and knee >= .05 and ankle >= .2:
                candidates.append((p, distance, knee, ankle))
        if len(candidates) != 1:
            continue
        receiver, reach, knee, ankle = candidates[0]
        pid = receiver['pid']; height = receiver['box'][3]-receiver['box'][1]
        # Another reachable player, even without usable knee/ankle poses,
        # makes the proposed receiver ambiguous.
        if any(p.get('pid') != pid and (d := racket_distance(point, p)) is not None and d <= .3
               for p in pframes.get(contact_pose, [])):
            continue
        previous = next((e for e in reversed(prior_hits) if e['frame'] < f), None)
        if previous is None or not previous.get('player_id') or not 0 < f-previous['frame'] <= round(1.5*fps):
            continue
        start = previous['frame']
        if previous['player_id'] == pid or not all(real(g) for g in range(start, outgoing[-1]+1)):
            continue
        source_pose = pose_at(start)
        source = [p for p in pframes.get(source_pose, []) if p.get('pid') == previous['player_id'] and usable(p)]
        if len(source) != 1:
            continue
        source = source[0]
        source_side, target_side = source['feet_court'][1]-net_y, receiver['feet_court'][1]-net_y
        source_reach = racket_distance(points[start], source)
        if (min(abs(source_side), abs(target_side)) < .5 or source_side*target_side >= 0
                or source_reach is None or not np.isfinite(source_reach) or source_reach > .6):
            continue
        source_frames = list(range(start+max(2, round(.08*fps)), start+max(2, round(.08*fps))+count))
        if source_frames[-1] >= f-radius:
            continue
        source_fit, outgoing_fit = smooth(source_frames), smooth(outgoing)
        if source_fit is None or outgoing_fit is None:
            continue
        xy = np.asarray([points[g] for g in range(start, outgoing[-1]+1)])
        if np.linalg.norm(np.diff(xy, axis=0), axis=1).max() > 2400*scale/fps:
            continue
        approach_pose = pose_at(f-radius)
        approach_player = [p for p in pframes.get(approach_pose, []) if p.get('pid') == pid and usable(p)]
        approach = racket_distance(points[f-radius], approach_player[0]) if len(approach_player) == 1 else None
        if approach is None or not np.isfinite(approach) or approach < .35 or approach-reach < .2:
            continue
        departure = []
        for g in outgoing:
            pose = pose_at(g)
            same = [p for p in pframes.get(pose, []) if p.get('pid') == pid and usable(p)]
            distance = racket_distance(points[g], same[0]) if len(same) == 1 else None
            if distance is None or not np.isfinite(distance) or distance < .35:
                break
            departure.append(dict(frame=g, pose_frame=pose, wrist_distance=distance))
        if (len(departure) != count or len({r['pose_frame'] for r in departure}) < 2
                or np.linalg.norm(np.asarray(points[outgoing[-1]])-point) < .5*height):
            continue
        before = dict(event)
        event.update(type='hit', confidence=min(event.get('confidence', .6), .7),
                     player_id=pid, player='near' if target_side < 0 else 'far')
        changes.append(dict(frame=f, previous_event=before, from_type='floor_bounce', to_type='hit',
            reason='observed_opponent_approach_and_low_racket_departure', source='inferred',
            player_id=pid, previous_hit_frame=start, previous_player_id=source['pid'],
            contact_pose_frame=contact_pose, wrist_distance=reach, knee_clearance=knee,
            ankle_clearance=ankle, approach_wrist_distance=approach,
            observed_frames=list(range(start, outgoing[-1]+1)), source_fit=source_fit,
            outgoing_fit=outgoing_fit, departure=departure))
    return changes
