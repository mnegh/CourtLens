"""Offline contact-approach repairs using genuine detector observations.

An event can land on a wrongly associated racket or shoe. Two incoming curves
may propose checks, but only corroborated detector centroids replace points.
"""
import numpy as np

from courtlens.pipeline.receiver_departure_observations import supported_crop_candidates
from courtlens.pipeline.trajectory import observation_spans, track_observations


def approach_windows(events, track, candidates, protected_frames=()):
    """Schedule bounded nonrecursive repairs at automatic contact hypotheses.

    Five original observations and their four-point suffix must agree. A prior
    contact may be the first anchor, never inside the fitted interval. At most
    0.08 seconds are extrapolated; a replacement cannot anchor another repair.
    """
    if candidates is None or not track.get('points_raw') or track.get('accepted') is None:
        return []
    times, xy, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    fps, scale = track['fps'], track['width']/1920.
    count, limit = max(5, round(.16*fps)+1), max(1, round(.08*fps))
    windows = []
    for event in events:
        frame = event['frame']; before = list(range(frame-count, frame))
        if event.get('source') != 'auto' or event['type'] not in ('hit', 'floor_bounce', 'wall_bounce'):
            continue
        if not any(a <= before[0] and frame+limit+1 <= b for a, b in spans):
            continue
        if (not observed[before].all()
                or any(before[0] <= f <= frame+limit-1 for f in protected_frames)
                or any(e is not event and before[0] < e['frame'] < frame+limit for e in events)
                or any(e.get('source') != 'auto' and before[0] <= e['frame'] < frame+limit for e in events)
                or not np.allclose(np.diff(times[before[0]:frame+limit]), 1/fps, rtol=1e-5, atol=1e-8)):
            continue
        fits = []
        for frames in (before, before[1:]):
            dt = times[frames]-times[frame]
            design = np.column_stack([np.ones(len(frames)), dt, dt*dt])
            coef = np.linalg.lstsq(design, xy[frames], rcond=None)[0]
            errors = np.linalg.norm(design@coef-xy[frames], axis=1)
            fits.append(dict(coefficients=coef, frames=frames,
                rms_px=float(np.sqrt(np.mean(errors**2))), max_error_px=float(errors.max())))
        if any(f['rms_px'] > 1.5*scale or f['max_error_px'] > 3*scale for f in fits):
            continue
        repairs = []
        for f in range(frame, frame+limit):
            if times[f]-times[before[-1]] > .08+1e-8:
                break
            dt = times[f]-times[frame]
            expected = np.asarray([np.array([1, dt, dt*dt])@fit['coefficients'] for fit in fits])
            old_errors = np.linalg.norm(expected-xy[f], axis=1)
            if (not observed[f] or old_errors.min() < 12*scale
                    or np.linalg.norm(expected[0]-expected[1]) > 4*scale):
                break
            raw = candidates[f] if f < len(candidates) else []
            choices = [c for c in raw if len(c) == 3 and np.isfinite(c).all() and .3 <= c[2] <= 1
                       and np.max(np.linalg.norm(expected-np.asarray(c[:2]), axis=1)) <= 4*scale]
            if len(choices) != 1:
                break
            repairs.append(dict(frame=f, original_candidate=list(choices[0]),
                previous_xy=xy[f].tolist(), expected_xy=expected.tolist(), old_errors_px=old_errors.tolist()))
        if not repairs:
            continue
        width, height = track['width'], track['height']; w, h = round(width/3), round(height/2)
        cx, cy = xy[frame]
        crop = [max(0, min(width-w, round(cx-w/2))), max(0, min(height-h, round(cy-h/2))), w, h]
        windows.append(dict(event_frame=frame, event_type=event['type'], crop=crop,
            first_frame=frame-count-1, last_frame=min(len(times)-3, frame+round(.48*fps)),
            anchor_frames=before, fits=[{k:v for k,v in fit.items() if k!='coefficients'} for fit in fits],
            proposed_repairs=repairs))
    return windows


def recover_approaches(events, track, candidates, case, protected_frames=()):
    """Revalidate a scheduled case and retain actual middle-view centroids.

    All anchors must be corroborated by three agreeing crop views too. Each
    replacement agrees with both incoming curves and an original raw candidate.
    A competing supported candidate near the old point vetoes that repair.
    This helper does not mutate tracks, create events, or assign a player ID.
    """
    keys = ('event_frame', 'first_frame', 'last_frame', 'crop')
    matches = [w for w in approach_windows(events, track, candidates, protected_frames)
               if all(w[k] == case.get(k) for k in keys)]
    if len(matches) != 1:
        return []
    window = matches[0]; rows = case.get('predictions', [])
    views = {r['frame']:r['views'] for r in rows}
    if len(views) != len(rows):
        return []
    scale = track['width']/1920.; points = track['points_raw']
    supported = {f:supported_crop_candidates(f, views.get(f, []), case['crop'], scale)
                 for f in window['anchor_frames']+[r['frame'] for r in window['proposed_repairs']]}
    for f in window['anchor_frames']:
        if sum(np.linalg.norm(np.asarray(c['xy'])-points[f]) <= 5*scale for c in supported[f]) != 1:
            return []
    repairs = []
    for row in window['proposed_repairs']:
        f = row['frame']; expected = np.asarray(row['expected_xy'])
        choices = [c for c in supported[f]
                   if np.max(np.linalg.norm(expected-np.asarray(c['xy']), axis=1)) <= 4*scale
                   and np.linalg.norm(np.asarray(c['xy'])-row['original_candidate'][:2]) <= 5*scale]
        if (len(choices) != 1 or any(np.linalg.norm(np.asarray(c['xy'])-row['previous_xy']) <= 6*scale
                                    for c in supported[f])):
            break
        chosen = choices[0]
        repairs.append(dict(row, **chosen, evidence='original_approach_and_raw_candidate_with_three_crop_views'))
    return repairs
