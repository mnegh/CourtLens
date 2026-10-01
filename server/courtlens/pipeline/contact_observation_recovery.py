"""Experimental contact-centre recovery with two-sided observed flight evidence.

Image-path extrapolations only select and check detector observations. They
never become measurements. Temporal views share a model and are correlated.
"""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.launch_crop_recovery import launch_crop
from courtlens.pipeline.trajectory import observation_spans, track_observations


def _player_at(times, pframes, stride, span, frame, player_id):
    a, b = span
    frames = [f for f in range(max(a, frame-stride), min(b, frame+stride)+1)
              if pframes.get(f) and abs(times[f]-times[frame]) <= .12+1e-8]
    if not frames:
        return None
    f = min(frames, key=lambda f: (abs(times[f]-times[frame]), f))
    matches = [p for p in pframes[f] if p.get('pid') == player_id]
    if len(matches) != 1:
        return None
    p = matches[0]
    box = np.asarray(p.get('box', []), float)
    confidence = p.get('conf', 0.)
    if (not np.isfinite(confidence) or confidence < .7 or box.shape != (4,)
            or not np.isfinite(box).all() or box[3] <= box[1]):
        return None
    return f, p, pframes[f]


def propose_contact_observations(track, event, events, pframes, stride):
    """Find a measured point inconsistent with converging, wrist-supported arcs.

Two overlapping windows on each side must fit well and extrapolate consistently.
No interpolated support, neighbouring contact, identity switch or camera cut is
allowed. The original automatic hit may be slightly early or late; this function
only proposes observation checks and never moves the event.
    """
    if (event.get('type') != 'hit' or event.get('source') != 'auto'
            or not event.get('player_id') or not track.get('points_raw')
            or not track.get('segments')):
        return []
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, xy, observed = track_observations(track)
    hit = event['frame']; fps = track['fps']; scale = track['width']/1920.
    if not 0 <= hit < len(times):
        return []
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    span = next(((a, b) for a, b in observation_spans(bounded, len(times))
                 if a <= hit <= b), None)
    if span is None:
        return []
    a, b = span
    count = max(5, round(.16*fps)); radius = max(1, round(.08*fps))
    proposals = []
    for frame in range(max(a+count, hit-radius), min(b-count, hit+radius)+1):
        if (not observed[frame-count:frame+count+1].all()
                or not .1 <= times[frame]-times[frame-count] <= .24+1e-8
                or not .1 <= times[frame+count]-times[frame] <= .24+1e-8):
            continue
        if any(e is not event and frame-count <= e['frame'] <= frame+count
               for e in events if e['type'] in ('hit', 'floor_bounce', 'wall_bounce')):
            continue
        windows = [list(range(frame-count, frame)), list(range(frame-count+1, frame)),
                   list(range(frame+1, frame+count+1)), list(range(frame+1, frame+count))]
        fits = []
        for frames in windows:
            dt = times[frames]-times[frame]
            design = np.column_stack([np.ones(len(frames)), dt, dt*dt])
            coefficients = np.linalg.lstsq(design, xy[frames], rcond=None)[0]
            errors = np.linalg.norm(design@coefficients-xy[frames], axis=1)
            fits.append(dict(point=coefficients[0].tolist(), velocity=coefficients[1].tolist(),
                rms_px=float(np.sqrt(np.mean(errors**2))), max_error_px=float(errors.max()),
                observed_frames=frames))
        if max(f['rms_px'] for f in fits) > 2*scale or max(f['max_error_px'] for f in fits) > 4*scale:
            continue
        points = np.asarray([f['point'] for f in fits])
        errors = np.linalg.norm(points-xy[frame], axis=1)
        agreement = float(np.linalg.norm(points[0]-points[2]))
        if (agreement > 12*scale or errors.min() < 12*scale
                or max(np.linalg.norm(points[i]-points[j]) for i, j in [(0, 1), (2, 3)]) > 5*scale):
            continue
        vi, vo = np.asarray(fits[0]['velocity']), np.asarray(fits[2]['velocity'])
        ni, no = np.linalg.norm(vi), np.linalg.norm(vo)
        if min(ni, no) < 192*scale:
            continue
        angle = float(np.degrees(np.arccos(np.clip(vi@vo/(ni*no), -1, 1))))
        if angle < 30:
            continue
        pose = _player_at(times, pframes, stride, span, frame, event['player_id'])
        if pose is None:
            continue
        pose_frame, player, others = pose
        distances = [racket_distance(p, player) for p in points]
        if any(d is None or not np.isfinite(d) or d > .35 for d in distances):
            continue
        if any(racket_distance(points[0], other) is not None
               and racket_distance(points[0], other) <= .3
               for other in others if other.get('pid') != event['player_id']):
            continue
        height = player['box'][3]-player['box'][1]
        if min(np.linalg.norm(xy[frame-count]-points[0]),
               np.linalg.norm(xy[frame+count]-points[2])) < .5*height:
            continue
        proposals.append(dict(hit_frame=hit, frame=frame, previous_xy=xy[frame].tolist(),
            fits=fits, agreement_px=agreement, errors_px=errors.tolist(), angle_degrees=angle,
            player_id=event['player_id'], pose_frame=pose_frame, wrist_distances=distances))
    return proposals


def recover_contact_observations(track, event, events, pframes, stride, raw, case):
    """Admit an actual middle-view centroid with complementary detector support.

The middle and another top crop candidate must agree at confidence >= .5. The
third view may be absent at the contact, but must not confidently support the old
location or a competing nearby location. An original full-frame candidate at
confidence >= .3 must independently exist within 12 scaled pixels of the new
centroid. Both observed image branches must support the replacement and halve
their old-point errors. This stricter geometry differs from one-sided launch
recovery; it is not a relaxation of that helper's three-view policy.
    """
    if (case.get('gap_frame') != event['frame']
            or case.get('crop') != launch_crop(track, event['frame'])):
        return []
    predictions = case.get('predictions', [])
    by_frame = {p['frame']: p['views'] for p in predictions}
    if len(by_frame) != len(predictions):
        return []
    scale = track['width']/1920.
    x, y, w, h = case['crop']
    audit = []
    for proposal in propose_contact_observations(track, event, events, pframes, stride):
        frame = proposal['frame']; views = by_frame.get(frame, [])
        if (len(views) != 3 or {v['position'] for v in views} != {0, 1, 2}
                or any(v['window_start'] != frame-v['position'] for v in views)):
            continue
        def valid(c):
            return len(c) == 3 and np.isfinite(c).all() and 0 <= c[2] <= 1
        if any(not valid(c) for v in views for c in v.get('crop', [])):
            continue
        middle = next(v for v in views if v['position'] == 1)
        if not middle.get('crop') or middle['crop'][0][2] < .5:
            continue
        candidate = middle['crop'][0]; point = np.asarray(candidate[:2])
        if not (x+.05*w < point[0] < x+.95*w and y+.05*h < point[1] < y+.95*h):
            continue
        supporting = [v['position'] for v in views if v.get('crop')
                      and v['crop'][0][2] >= .5
                      and np.linalg.norm(np.asarray(v['crop'][0][:2])-point) <= 5*scale]
        if len(supporting) < 2:
            continue
        old = np.asarray(proposal['previous_xy'])
        competing = [c for v in views for c in v.get('crop', []) if c[2] >= .5
                     and (np.linalg.norm(np.asarray(c[:2])-old) <= 6*scale
                          or 5*scale < np.linalg.norm(np.asarray(c[:2])-point) <= 12*scale)]
        if competing:
            continue
        candidates = raw.get('candidates', [])
        if not 0 <= frame < len(candidates):
            continue
        corroborating = [c for c in candidates[frame] if valid(c) and c[2] >= .3
                         and np.linalg.norm(np.asarray(c[:2])-point) <= 12*scale]
        if not corroborating:
            continue
        errors = np.linalg.norm(np.asarray([f['point'] for f in proposal['fits']])-point, axis=1)
        if np.any(errors > 12*scale) or np.any(errors > .5*np.asarray(proposal['errors_px'])):
            continue
        audit.append(dict(frame=frame, xy=point.tolist(), confidence=float(candidate[2]),
            previous_xy=proposal['previous_xy'], proposal=proposal,
            candidate_errors_px=errors.tolist(), supporting_temporal_positions=supporting,
            temporal_views=views, original_candidates=corroborating,
            evidence='two_sided_observed_arcs_with_middle_crop_and_original_candidate'))
    return audit
