"""Experimental arbitration between learned hits and weak wall guesses.

A geometric wall score is not calibrated against the learned hit probability.
Independent motion and wrist support can preserve the learned hypothesis for
later contextual checks. This never creates a hit absent from the classifier.
"""
import numpy as np

from courtlens.pipeline.release_apex import wrist_distance
from courtlens.pipeline.trajectory import observation_spans, track_observations


def racket_support(track, hit, pframes, stride, *, service_geometry=None):
    """Check two observed flight branches meeting near one visible wrist."""
    if (not track.get('points_raw') or 'segments' not in track
            or hit['type'] != 'hit' or hit.get('source', 'auto') != 'auto'
            or hit.get('confidence') is None or not np.isfinite(hit['confidence'])
            or hit['confidence'] < .6):
        return None
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, pixels, observed = track_observations(track)
    h = hit['frame']
    if isinstance(h, bool) or not isinstance(h, (int, np.integer)):
        return None
    count = max(5, round(.16*track['fps']))
    before, after = list(range(h-count, h)), list(range(h+1, h+count+1))
    frames = before+[h]+after
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    span = next(((a, b) for a, b in spans if a <= frames[0] and frames[-1] <= b), None)
    if span is None or not observed[frames].all():
        return None
    scale = track['width']/1920.
    if not np.isfinite(scale) or scale <= 0:
        return None
    fits = []
    for side in (before, after):
        time = times[side]-times[h]
        if not .10-1e-8 <= np.ptp(time) <= .24+1e-8:
            return None
        design = np.column_stack([np.ones(len(side)), time, time*time])
        coefficients = np.linalg.lstsq(design, pixels[side], rcond=None)[0]
        errors = np.linalg.norm(design@coefficients-pixels[side], axis=1)
        fits.append(dict(frames=side, xy=coefficients[0].tolist(),
            velocity=coefficients[1].tolist(), rms_px=float(np.sqrt(np.mean(errors**2))),
            max_error_px=float(errors.max())))
    vi, vo = [np.asarray(f['velocity']) for f in fits]
    ni, no = float(np.linalg.norm(vi)), float(np.linalg.norm(vo))
    angle = float(np.degrees(np.arccos(np.clip(vi@vo/max(ni*no, 1e-8), -1, 1))))
    separation = float(np.linalg.norm(np.asarray(fits[0]['xy'])-fits[1]['xy']))
    errors = [float(np.linalg.norm(np.asarray(f['xy'])-pixels[h])) for f in fits]
    # A feed rebound can be near its apex when the racket launches it. Only
    # the opt-in boundary caller supplies service geometry; ordinary racket
    # checks retain their minimum velocity on both branches.
    slow_launch = (service_geometry is not None and 30*scale <= ni < 192*scale
                   and no >= max(768*scale, 4*ni))
    # Allow modest centroid noise while demanding a resolved contact turn.
    # These development thresholds are not probabilities or accuracy bounds.
    if (any(f['rms_px'] > 3*scale or f['max_error_px'] > 6*scale for f in fits)
            or (min(ni, no) < 192*scale and not slow_launch) or angle < 30
            or separation > 12*scale or max(errors) > 12*scale):
        return None
    a, b = span
    nearby = [g for g in range(max(a, h-stride), min(b, h+stride)+1)
              if pframes.get(g) and abs(times[g]-times[h]) <= .12+1e-8]
    if not nearby:
        return None
    g = min(nearby, key=lambda g: (abs(times[g]-times[h]), g))
    players = pframes[g]
    poses = []
    for player in players:
        box = np.asarray(player.get('box', []), float)
        if (box.shape != (4,) or not np.isfinite(box).all() or box[3] <= box[1]
                or not player.get('pid') or player.get('conf') is None or not np.isfinite(player['conf'])
                or player['conf'] < .7):
            continue
        reach = wrist_distance(pixels[h], player)
        if reach is not None and np.isfinite(reach) and reach <= .35:
            poses.append(dict(pid=player['pid'], distance=reach, height=float(box[3]-box[1])))
    if len(poses) != 1:
        return None
    pose = poses[0]
    for other in players:
        if other.get('pid') == pose['pid'] or len(other.get('box', [])) != 4:
            continue
        distance = wrist_distance(pixels[h], other)
        if distance is not None and distance <= .3:
            return None
    approach = float(np.linalg.norm(pixels[before[0]]-pixels[h])) / pose['height']
    departure = float(np.linalg.norm(pixels[after[-1]]-pixels[h])) / pose['height']
    if slow_launch:
        net_y, serve_depth = service_geometry
        player = next(p for p in players if p.get('pid') == pose['pid'])
        feet = player.get('feet_court')
        relative_y = (pixels[h, 1]-player['box'][1]) / pose['height']
        rise = pixels[before[-1]]-pixels[before[0]]
        if (not np.isfinite([net_y, serve_depth]).all() or serve_depth <= 0
                or feet is None or len(feet) != 2 or not np.isfinite(feet).all()
                or abs(feet[1]-net_y) < serve_depth or pose['distance'] > .2
                or not .35 <= relative_y <= .8 or approach < .06 or departure < .4
                or rise[1] > -.05*pose['height'] or abs(rise[0]) > .8*abs(rise[1])
                or np.any(np.diff(pixels[before, 1]) > .01*pose['height'])):
            return None
    elif min(approach, departure) < .25:
        return None
    return dict(frame=h, fits=fits, angle=angle, velocities=[ni, no],
                fit_separation=separation, contact_errors=errors, pose_frame=g, poses=poses,
                **({'service_acceleration': dict(approach_body_heights=approach,
                    departure_body_heights=departure, contact_body_fraction=relative_y,
                    feet_court=list(feet), net_y=net_y, serve_depth=serve_depth)}
                   if slow_launch else {}))


def resolve_racket_wall_conflicts(walls, learned, track, pframes, stride):
    """Remove only a weak wall competing with one supported learned hit.

    Strong/manual walls, ambiguous nearby classes and contacts inside either
    support branch remain unchanged. Returning a hit to ordinary processing
    does not exempt it from handling, floor/wall or reach checks downstream.
    """
    kept, audit = [], []
    for wall in walls:
        confidence = wall.get('confidence', np.nan)
        nearby = [e for e in learned if abs(e['frame']-wall['frame']) <= 3]
        hits = [e for e in nearby if e['type'] == 'hit' and e.get('confidence') is not None
                and np.isfinite(e['confidence']) and e['confidence'] >= .6]
        if (wall['type'] != 'wall_bounce' or wall.get('source', 'auto') != 'auto'
                or confidence is None or not np.isfinite(confidence) or confidence > .7 or len(hits) != 1
                or any(e.get('confidence') is not None and e['confidence'] > confidence for e in nearby)):
            kept.append(wall)
            continue
        hit = hits[0]
        support = racket_support(track, hit, pframes, stride)
        if support is None:
            kept.append(wall)
            continue
        first, last = support['fits'][0]['frames'][0], support['fits'][1]['frames'][-1]
        if any(e is not hit and e is not wall and first <= e['frame'] <= last
               for e in learned+walls):
            kept.append(wall)
            continue
        audit.append(dict(frame=wall['frame'], hit_frame=hit['frame'],
            wall_confidence=confidence, hit_confidence=hit['confidence'], evidence=support,
            reason='observed_racket_turn_supports_competing_learned_hit', source='inferred'))
    return kept, audit
