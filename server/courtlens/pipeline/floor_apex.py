"""Experimental floor-supported rejection of smooth airborne wall hypotheses.

Two unanchored gravity/drag fits must independently start near the observed floor
turn and remain away from every wall. Their positions are hypotheses, never new
detector observations or speed ground truth. Suppressed contact timestamps can
retain their observed activity for rally grouping, without creating a contact.
"""
from copy import deepcopy

import numpy as np

from courtlens.models_ml.flight import fit_flight
from courtlens.pipeline.trajectory import observation_spans, track_observations
from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes


def filter_floor_apexes(events, track, calibration, spec):
    if (not track.get('points_raw') or 'segments' not in track
            or spec.sport != 'padel'):
        return events, []
    error = calibration.get('pose_reproj_error_px')
    scale = float(track['width']) / 1920.
    if (not np.isfinite(scale) or scale <= 0 or error is None
            or not np.isfinite(error) or error < 0 or error / scale > 8):
        return events, []
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    _, candidates = filter_smooth_wall_apexes(events, bounded)
    ordered = sorted(events, key=lambda e: e['frame'])
    camera = deepcopy(calibration)
    k = np.asarray(camera['camera_matrix'], float).copy()
    k[:2] /= scale
    camera['camera_matrix'] = k.tolist()
    camera['pose_reproj_error_px'] = error / scale
    radius = max(2, round(.12 * track['fps']))
    audit = []
    for candidate in candidates:
        f, last = candidate['frame'], candidate['observed_frames'][-1]
        floor = next((e for e in reversed(ordered) if e['frame'] < f), None)
        if (floor is None or floor['type'] != 'floor_bounce'
                or floor.get('confidence') is None
                or not np.isfinite(floor['confidence']) or floor['confidence'] < .7):
            continue
        h = floor['frame']
        if (not .16-1e-8 <= times[f]-times[h] <= .8+1e-8
                or not any(a <= h-radius and last <= b for a, b in spans)
                or not observed[h-radius:last+1].all()
                or np.max(np.diff(times[h-radius:last+1])) > .08+1e-8):
            continue
        targets = [e for e in events if e['frame'] == f and e['type'] == 'wall_bounce']
        if len(targets) != 1 or any(e is not floor and e is not targets[0]
                                   and h <= e['frame'] <= last for e in events):
            continue
        # A typed floor alone is insufficient: require an observed downward to
        # upward image turn, with temporal support on both sides.
        if (h+radius >= f or not .06 <= times[h]-times[h-radius] <= .2
                or not .06 <= times[h+radius]-times[h] <= .2
                or pixels[h, 1]-pixels[h-radius, 1] < 2*scale
                or pixels[h+radius, 1]-pixels[h, 1] > -2*scale):
            continue
        fits = []
        for first in (h+1, h+2):
            frames = np.arange(first, last+1)
            fit = fit_flight(times[frames], pixels[frames]/scale, camera, spec,
                             contact_time=times[h])
            if (fit.get('reason') is not None or fit.get('speed_kmh') is None
                    or not .033 < fit['p0'][2] <= .3 or fit['v0'][2] <= 0
                    or fit['rms_px'] > 1.5 or fit['max_error_px'] > 3):
                break
            path = np.asarray([fit['p0']] + fit['points_3d'])
            clearance = float(np.min(np.column_stack([
                path[:, 0], spec.width-path[:, 0], path[:, 1], spec.length-path[:, 1]])))
            if clearance < 1.:
                break
            fits.append(dict(first_frame=int(first), last_frame=last,
                             nearest_wall_m=clearance, **fit))
        if len(fits) != 2:
            continue
        # Both fits share observations. Agreement is a sensitivity check, not
        # two independent measurements of depth or speed.
        shared_error = float(np.max(np.linalg.norm(
            np.asarray(fits[0]['points_3d'][1:])-fits[1]['points_3d'], axis=1)))
        if shared_error > .3:
            continue
        audit.append(dict(candidate, floor_frame=h,
                          observed_floor_frames=list(range(h-radius, h+radius+1)),
                          observed_flight_frames=list(range(h+1, last+1)),
                          fits=fits, shared_path_difference_m=shared_error,
                          observed_support=[dict(frame=g, time_s=float(times[g]),
                                                 xy=pixels[g].tolist())
                                            for g in range(h-radius, last+1)],
                          reason='observed_floor_turn_and_stable_airborne_apex',
                          reference_inputs_used=False, numerical_speed_ground_truth=False))
    removed = {row['frame'] for row in audit}
    return [e for e in events if not (e['frame'] in removed and e['type'] == 'wall_bounce'
                                    and e.get('source', 'auto') == 'auto')], audit


def floor_activity_frames(events, track, audit):
    """Keep real ball motion when a floor-supported wall label was removed.

Recheck the surviving floor, exact observations/clock and identity span. This
does not establish live play: the rally segmenter still requires hits and never
uses ball_activity for a serve, shot or winner decision.
"""
    if not audit or not track.get('points_raw') or 'segments' not in track:
        return []
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    floors = {e['frame'] for e in events if e['type'] == 'floor_bounce'
              and e.get('confidence') is not None and np.isfinite(e['confidence'])
              and e['confidence'] >= .7}
    result = set()
    for row in audit:
        f, h = row.get('frame'), row.get('floor_frame')
        support = row.get('observed_support', [])
        if (row.get('reason') != 'observed_floor_turn_and_stable_airborne_apex'
                or h not in floors or not isinstance(f, int) or not support):
            continue
        frames = [s.get('frame') for s in support]
        if (not all(isinstance(g, int) for g in frames)
                or not 0 <= frames[0] <= h < f <= frames[-1] < len(times)
                or frames != list(range(frames[0], frames[-1]+1))
                or not any(a <= frames[0] and frames[-1] <= b for a, b in spans)
                or any(h < e['frame'] <= frames[-1] for e in events)):
            continue
        if all(observed[s['frame']] and s.get('time_s') == float(times[s['frame']])
               and s.get('xy') == pixels[s['frame']].tolist() for s in support):
            result.add(f)
    return sorted(result)
