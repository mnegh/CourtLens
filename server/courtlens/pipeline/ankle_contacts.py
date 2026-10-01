"""Offline recovery of a separate observed ball around an ankle-derived hit.

Pose persistence schedules a crop. A new path needs actual, corroborated detector
centroids, coherent motion and explicit separation from footwear. No reference
labels, fitted coordinates, calibration or numerical speeds enter this logic.
"""
from copy import deepcopy

import numpy as np

from courtlens.pipeline.ankle_reacquisition import _pose_at, _height, _ankles
from courtlens.pipeline.launch_crop_recovery import launch_crop
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans, track_observations


def _ankle_support(frame, times, pixels, observed, pframes, stride, first, last):
    if not observed[frame]:
        return None
    pose = _pose_at(frame, times, pframes, stride, first, last)
    choices = []
    for player in pframes.get(pose, []):
        height = _height(player)
        if height is None:
            continue
        for side, ankle in _ankles(player):
            offset = (pixels[frame]-ankle[:2])/height
            if np.linalg.norm(offset) <= .16:
                choices.append(dict(frame=frame, pose_frame=pose, pid=player['pid'],
                    side=side, offset=offset.tolist(), ankle=ankle[:2], height=height))
    return choices[0] if len(choices) == 1 else None


def propose_ankle_contacts(track, events, pframes, stride):
    """Schedule observed ankle runs containing a unique automatic hit."""
    if not track.get('points_raw') or 'segments' not in track:
        return []
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, pixels, observed = track_observations(track)
    cuts = sorted(set(track.get('break_frames', [])+track.get('identity_break_frames', [])))
    spans = observation_spans({**track, 'break_frames': cuts}, len(times))
    count = max(6, round(.24*track['fps'])+1)
    radius = max(count, round(.32*track['fps']))
    proposals = []
    for event in events:
        if event['type'] != 'hit' or event.get('source', 'auto') != 'auto':
            continue
        hit = event['frame']
        if sum(e['frame'] == hit for e in events) != 1:
            continue
        span = next(((a,b) for a,b in spans if a <= hit <= b), None)
        if span is None:
            continue
        a,b = span
        support = [_ankle_support(f, times, pixels, observed, pframes, stride, a, b)
                   for f in range(max(a, hit-radius), min(b, hit+radius)+1)]
        support = [r for r in support if r is not None]
        eligible = []
        for i in range(len(support)-count+1):
            rows = support[i:i+count]; frames = [r['frame'] for r in rows]
            if (not frames[0] <= hit <= frames[-1]
                    or frames != list(range(frames[0], frames[-1]+1))
                    or len({(r['pid'],r['side']) for r in rows}) != 1
                    or len({r['pose_frame'] for r in rows}) < 3
                    or not .20-1e-8 <= np.ptp(times[frames]) <= .40+1e-8):
                continue
            spread = float(np.linalg.norm(np.ptp([r['offset'] for r in rows], axis=0)))
            motion = float(np.linalg.norm(np.ptp([r['ankle'] for r in rows], axis=0))
                           /np.median([r['height'] for r in rows]))
            if spread <= .12 and motion >= .04:
                eligible.append(dict(support=rows, relative_spread=spread, relative_ankle_motion=motion))
        if not eligible:
            continue
        best = min(eligible, key=lambda r:(abs((r['support'][0]['frame']+r['support'][-1]['frame'])/2-hit), r['support'][0]['frame']))
        first, last = hit-round(.32*track['fps']), hit+round(.64*track['fps'])
        if (first < 2 or last+2 >= len(times)
                or any(first-2 < cut <= last+2 for cut in cuts)):
            continue
        crop = launch_crop(track, hit)
        if crop is not None:
            proposals.append(dict(gap_frame=hit, first_frame=first, last_frame=last,
                                  crop=crop, event=deepcopy(event), **best))
    return proposals


def _motion_run(rows, times, scale):
    """Check observed movement, allowing one unresolved physical contact."""
    frames = [r['frame'] for r in rows]
    if len(frames) < 3:
        return False
    xy = np.asarray([r['xy'] for r in rows]); t = times[frames]-times[frames[0]]
    v = np.diff(xy, axis=0)/np.diff(t)[:,None]
    speed = np.linalg.norm(v, axis=1)
    if (np.min(speed) < 20*scale or np.max(speed) > 2400*scale
            or np.linalg.norm(np.ptp(xy,axis=0)) < 5*scale):
        return False
    def smooth(lo, hi):
        tt = t[lo:hi]; points = xy[lo:hi]
        design = np.column_stack([np.ones(len(tt)),tt,tt*tt])
        errors = np.linalg.norm(design@np.linalg.lstsq(design,points,rcond=None)[0]-points,axis=1)
        return np.sqrt(np.mean(errors**2)) <= 2*scale and errors.max() <= 4*scale
    if smooth(0,len(rows)):
        return True
    # The shared turning observation can belong to both image branches. This
    # checks motion only; it does not assign floor/wall/racket semantics.
    return any(smooth(0,i+1) and smooth(i,len(rows)) for i in range(2,len(rows)-2))


def recover_ankle_contact(track, events, pframes, stride, case):
    """Return detector evidence and an isolated segment plan, without mutation.

    Require a coherent primary run containing the suspect hit. Additional runs
    may connect across <=0.12 s only when both measured endpoint velocities
    support that connection. Gaps never become measurements. Every discarded
    genuine point must still be on the independently verified same ankle.
    """
    proposals = [p for p in propose_ankle_contacts(track, events, pframes, stride)
                 if p['gap_frame'] == case.get('gap_frame')]
    if len(proposals) != 1:
        return None
    proposal = proposals[0]
    if any(case.get(k) != proposal[k] for k in ['first_frame','last_frame','crop']):
        return None
    if 'proposal' in case and case['proposal'] != proposal:
        return None
    predictions = case.get('predictions', [])
    if [r['frame'] for r in predictions] != list(range(case['first_frame'],case['last_frame']+1)):
        return None
    times, pixels, observed = track_observations(track)
    cuts = track.get('break_frames', [])+track.get('identity_break_frames', [])
    spans = observation_spans({**track,'break_frames':cuts},len(times))
    hit = case['gap_frame']; a,b = next((a,b) for a,b in spans if a <= hit <= b)
    scale = track['width']/1920.
    candidates = []
    for row in predictions:
        f, views = row['frame'], row['views']
        if not a <= f-2 <= f+2 <= b:
            continue
        if (len(views) != 3 or any(not v.get('crop') or any(len(c) != 3
                or not np.isfinite(c).all() or not 0 <= c[2] <= 1 for c in v['crop']) for v in views)):
            continue
        xy = _stable_candidate(f, views, case['crop'], scale)
        if xy is None or (observed[f] and np.linalg.norm(xy-pixels[f]) < 25*scale):
            continue
        # A similarly strong separate blob is a competing identity, even if the
        # incidental candidate ordering picked the same first blob in each view.
        if any(any(c[2] >= .5 and np.linalg.norm(np.asarray(c[:2])-xy) > 8*scale
                   for c in v['crop'][1:]) for v in views):
            continue
        g = _pose_at(f,times,pframes,stride,a,b)
        ankles = [np.linalg.norm(xy-k[:2])/_height(p) for p in pframes.get(g,[])
                  if _height(p) is not None for _,k in _ankles(p)]
        if not ankles or min(ankles) <= .2:
            continue
        middle = next(v for v in views if v['position']==1)
        candidates.append(dict(frame=f, xy=xy.tolist(), confidence=middle['crop'][0][2],
            previous_observed=bool(observed[f]), previous_xy=pixels[f].tolist() if observed[f] else None,
            nearest_ankle_distance=float(min(ankles)), temporal_views=deepcopy(views)))
    runs = []
    for r in candidates:
        if not runs or r['frame'] != runs[-1][-1]['frame']+1:
            runs.append([])
        runs[-1].append(r)
    runs = [run for run in runs if _motion_run(run,times,scale)]
    primary = [run for run in runs if run[0]['frame'] <= hit <= run[-1]['frame']
               and len(run) >= max(6,round(.24*track['fps'])+1)
               and .20-1e-8 <= times[run[-1]['frame']]-times[run[0]['frame']] <= .40+1e-8]
    if len(primary) != 1:
        return None
    recovered = list(primary[0]); bridges = []
    for run in runs:
        if run[0]['frame'] <= recovered[-1]['frame']:
            continue
        before, after = recovered[-2:], run[:2]
        first, last = before[-1]['frame'], after[0]['frame']; dt = times[last]-times[first]
        if not 0 < dt <= .12+1e-8:
            break
        v0 = (np.asarray(before[1]['xy'])-before[0]['xy'])/(times[first]-times[before[0]['frame']])
        v1 = (np.asarray(after[1]['xy'])-after[0]['xy'])/(times[after[1]['frame']]-times[last])
        displacement = np.asarray(after[0]['xy'])-before[1]['xy']
        errors = [float(np.linalg.norm(displacement-dt*v)) for v in (v0,v1)]
        if max(errors) > 6*scale or np.dot(v0,v1) <= 0:
            break
        bridges.append(dict(before_frame=first,after_frame=last,elapsed_s=float(dt),errors_px=errors))
        recovered.extend(run)
    first,last = recovered[0]['frame'], recovered[-1]['frame']
    if any(e['frame'] != hit and first <= e['frame'] <= last for e in events):
        return None
    pid, side = proposal['support'][0]['pid'], proposal['support'][0]['side']
    ankle_rows = list(proposal['support'])
    end = proposal['support'][-1]['frame']
    # Extend through the same ankle only, allowing short unobserved gaps. No
    # longer or differently supported tail is silently removed.
    for f in range(end+1,min(b,case['last_frame'])+1):
        if not observed[f]:
            if times[f]-times[end] > .12+1e-8:
                break
            continue
        row = _ankle_support(f,times,pixels,observed,pframes,stride,a,b)
        if row is None or (row['pid'],row['side']) != (pid,side):
            break
        offsets = [r['offset'] for r in ankle_rows]+[row['offset']]
        if np.linalg.norm(np.ptp(offsets,axis=0)) > .12:
            break
        ankle_rows.append(row); end = f
    end = max(end,last)
    selected = {r['frame'] for r in recovered}
    shoe_frames = {r['frame'] for r in ankle_rows}
    missing = [f for f in range(first,end+1) if f not in selected]
    if any(observed[f] and f not in shoe_frames for f in missing):
        return None
    if any(e.get('source','auto') != 'auto' and first <= e['frame'] <= end for e in events):
        return None
    new_spans = ([[a,first-1]] if a < first else [])+[[first,last]]+([[end+1,b]] if end < b else [])
    return dict(proposal=proposal, recovered=recovered, missing_frames=missing,
        masked_observed_frames=[f for f in missing if observed[f]], ankle_support=ankle_rows,
        gap_bridges=bridges, previous_span=[a,b], new_spans=new_spans,
        identity_boundaries=sorted({first,last+1,end+1}),
        reason='observed_crop_path_separate_from_persistent_ankle',source='inferred',
        reference_inputs_used=False)
