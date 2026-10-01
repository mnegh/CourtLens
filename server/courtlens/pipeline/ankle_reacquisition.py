"""Offline recovery after an occlusion reacquires a moving ankle instead of a ball.

Pose persistence schedules a crop check. Only a separate, corroborated sequence
of actual crop detections can replace the ankle path. Missing frames stay missing
and the recovered sequence starts a separate observation span.
"""
from copy import deepcopy

import numpy as np

from courtlens.pipeline.launch_crop_recovery import launch_crop
from courtlens.pipeline.release_apex import wrist_distance
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans, track_observations


def _pose_at(frame, times, pframes, stride, first, last):
    nearby = [g for g in range(max(first, frame-stride), min(last, frame+stride)+1)
              if pframes.get(g) and abs(times[g]-times[frame]) <= .12+1e-8]
    return min(nearby, key=lambda g: (abs(times[g]-times[frame]), g)) if nearby else None


def _height(player):
    box = np.asarray(player.get('box', []), float)
    confidence = player.get('conf')
    if (box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0]
            or box[3] <= box[1] or not player.get('pid') or confidence is None
            or not np.isfinite(confidence) or confidence < .7):
        return None
    return float(box[3]-box[1])


def _ankles(player):
    return [(side, k) for side, k in enumerate(player.get('kps', [])[15:17])
            if len(k) == 3 and np.isfinite(k).all() and k[2] >= .7]


def propose_ankle_reacquisitions(track, pframes, stride):
    if not track.get('points_raw') or 'segments' not in track:
        return []
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    count = max(6, round(.28*track['fps'])+1)
    result = []
    for first, last in observation_spans(bounded, len(times)):
        for start in range(first+2, last-count+2):
            if not observed[start] or observed[start-1]:
                continue
            previous = start-2
            while previous >= first and not observed[previous]:
                previous -= 1
            # Use actual elapsed times across the missing samples.
            if (previous < first+2 or not .08-1e-8 <= times[start-1]-times[previous] <= .24+1e-8
                    or not observed[previous-2:previous+1].all()):
                continue
            frames = list(range(start, start+count))
            if not observed[frames].all() or not .24-1e-8 <= np.ptp(times[frames]) <= .4+1e-8:
                continue
            support = []
            for f in frames:
                g = _pose_at(f, times, pframes, stride, first, last)
                choices = []
                for player in pframes.get(g, []):
                    height = _height(player)
                    if height is None:
                        continue
                    for side, ankle in _ankles(player):
                        offset = (pixels[f]-ankle[:2])/height
                        distance = float(np.linalg.norm(offset))
                        if distance <= .16:
                            choices.append(dict(frame=f, pose_frame=g, pid=player['pid'],
                                side=side, distance=distance, offset=offset.tolist(),
                                ankle=ankle[:2], height=height))
                if len(choices) != 1:
                    break
                support.append(choices[0])
            if (len(support) != count or len({(r['pid'], r['side']) for r in support}) != 1
                    or len({r['pose_frame'] for r in support}) < 3):
                continue
            spread = float(np.linalg.norm(np.ptp([r['offset'] for r in support], axis=0)))
            motion = float(np.linalg.norm(np.ptp([r['ankle'] for r in support], axis=0))
                           /np.median([r['height'] for r in support]))
            if spread > .12 or motion < .04:
                continue
            pid, side = support[0]['pid'], support[0]['side']
            g = _pose_at(previous, times, pframes, stride, first, last)
            players = [p for p in pframes.get(g, []) if p.get('pid') == pid and _height(p) is not None]
            if len(players) != 1:
                continue
            player = players[0]
            reach = wrist_distance(pixels[previous], player)
            ankle = next((k for s, k in _ankles(player) if s == side), None)
            if (reach is None or reach > .6 or ankle is None
                    or np.linalg.norm(pixels[previous]-ankle[:2])/_height(player) <= .35):
                continue
            result.append(dict(frame=start, previous_frame=previous, observed_frames=frames,
                player_id=pid, ankle_side=side, ankle_support=support, relative_spread=spread,
                relative_ankle_motion=motion, previous_wrist_distance=reach))
    return result


def recover_ankle_reacquisition(track, pframes, stride, case):
    """Return actual replacement detections and an uncertain gap, or abstain.

    A complete three-frame alternative must stay near the same player's wrist,
    away from every visible ankle, move smoothly and depart from the wrist.
    The original ankle observations remain in raw detector candidates for audit.
    """
    proposals = [p for p in propose_ankle_reacquisitions(track, pframes, stride)
                 if p['frame'] == case.get('gap_frame')]
    if len(proposals) != 1:
        return None
    proposal = proposals[0]
    start, previous = proposal['frame'], proposal['previous_frame']
    first, last = previous-2, proposal['observed_frames'][-1]+2
    if (case.get('proposal') != proposal or case.get('crop') != launch_crop(track, start)
            or case.get('first_frame') != first or case.get('last_frame') != last):
        return None
    predictions = case.get('predictions', [])
    if [r['frame'] for r in predictions] != list(range(first, last+1)):
        return None
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    span = next(((a,b) for a,b in observation_spans(bounded,len(times))
                 if a <= previous and last <= b), None)
    if span is None:
        return None
    if (first < 2 or last+2 >= len(times)
            or any(first-2 < cut <= last+2 for cut in bounded['break_frames'])):
        return None
    a, b = span
    scale = track['width']/1920.
    recovered = []
    for row in predictions:
        f, views = row['frame'], row['views']
        if f < start:
            continue
        if (len(views) != 3 or any(not v.get('crop') or len(v['crop'][0]) != 3
                or not np.isfinite(v['crop'][0]).all() or not .5 <= v['crop'][0][2] <= 1 for v in views)):
            continue
        xy = _stable_candidate(f, views, case['crop'], scale)
        if xy is None or not observed[f]:
            continue
        g = _pose_at(f, times, pframes, stride, a, b)
        players = pframes.get(g, [])
        same = [p for p in players if p.get('pid') == proposal['player_id'] and _height(p) is not None]
        if len(same) != 1:
            continue
        player = same[0]; height = _height(player)
        wrist = wrist_distance(xy, player)
        ankle = next((k for side,k in _ankles(player) if side == proposal['ankle_side']), None)
        if (wrist is None or wrist > .6 or ankle is None
                or np.linalg.norm(pixels[f]-ankle[:2])/height > .16
                or np.linalg.norm(xy-pixels[f])/height < .3):
            continue
        ambiguous = False
        for p in players:
            h = _height(p)
            if h is None:
                continue
            if any(np.linalg.norm(xy-k[:2])/h <= .2 for _,k in _ankles(p)):
                ambiguous = True
            distance = wrist_distance(xy, p)
            if p.get('pid') != proposal['player_id'] and distance is not None and distance <= .3:
                ambiguous = True
        if ambiguous:
            continue
        middle = next(v for v in views if v['position'] == 1)
        recovered.append(dict(frame=f, xy=xy.tolist(), confidence=float(middle['crop'][0][2]),
            previous_xy=pixels[f].tolist(), pose_frame=g, wrist_distance=wrist, height=height,
            temporal_views=deepcopy(views)))
    # Do not accept isolated replacements or create a fit across missing frames.
    runs = []
    for row in recovered:
        if not runs or row['frame'] != runs[-1][-1]['frame']+1:
            runs.append([])
        runs[-1].append(row)
    runs = [run for run in runs if len(run) >= 3]
    if len(runs) != 1:
        return None
    run = runs[0]; frames = [r['frame'] for r in run]
    if not .08-1e-8 <= np.ptp(times[frames]) <= .24+1e-8:
        return None
    xy = np.asarray([r['xy'] for r in run]); dt = np.diff(times[frames])
    velocity = np.diff(xy,axis=0)/dt[:,None]
    if (np.max(np.linalg.norm(velocity,axis=1)) > 2400*scale
            or np.any(np.sum(velocity[:-1]*velocity[1:],axis=1) <= 0)
            or np.linalg.norm(xy[-1]-xy[0]) < 5*scale
            or run[-1]['wrist_distance'] <= run[0]['wrist_distance']):
        return None
    # Every replaced/disconnected point must belong to the verified ankle run.
    # A longer unknown tail is not silently discarded or rejoined.
    if frames[-1] != last or b != last:
        return None
    return dict(proposal=proposal, recovered=run,
        disconnected_frames=list(range(start,frames[0])),
        missing_frames=list(range(previous+1,frames[0])),
        previous_span=list(span), new_spans=[[a,previous],[frames[0],b]],
        identity_boundary=frames[0], reason='crop_ball_departure_separate_from_ankle_reacquisition',
        source='inferred', reference_inputs_used=False)
