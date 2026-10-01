"""Offline launch validation using observed racket reversals across a boundary.

The incoming image curve only checks an outgoing physics fit. It supplies no
3D anchor or replacement observation, and never joins the tracking identities.
"""
import cv2
import numpy as np

from courtlens.models_ml.flight import simulate_flight
from courtlens.pipeline.flight_stability import fit_with_launch_stability
from courtlens.pipeline.launch_crop_context import fit_with_crop_context
from courtlens.pipeline.racket_wall_conflicts import racket_support
from courtlens.pipeline.trajectory import observation_spans, track_observations


def adjacent_contact_segments(track, frame):
    """Return the original adjacent pair, never a pair invented around a gap."""
    spans = track.get('segments', [])
    return next(((a, b, c, d) for (a, b), (c, d) in zip(spans, spans[1:])
                 if c == b+1 and frame in (b, c)), None)


def validate_boundary_launch(track, selection, result, calibration, events, pframes, stride,
                             *, service_geometry=None):
    """Require supported incoming and outgoing motion to meet at the same time.

Recompute contact support from current observations, poses and event boundaries.
Allow at most 0.04 s forward timing uncertainty, ending at the first selected
outgoing observation. Both image curves use the same offset; spatial closeness
at unrelated times is insufficient. Tolerances are engineering checks, not a
calibrated speed confidence or proof of monocular depth.
    """
    result = dict(result)
    if result.get('speed_kmh') is None:
        return result
    hit = selection['hit_frame']
    pair = adjacent_contact_segments(track, hit)
    if pair is None:
        return result
    audit = dict(checked=False, reason='boundary_contact_unsupported')
    result['boundary_launch'] = audit

    def reject(reason):
        audit['reason'] = reason
        result.update(candidate_kmh=result['speed_kmh'], speed_kmh=None, reason=reason)
        return result

    times, pixels, observed = track_observations(track)
    a, b, c, d = pair
    frames = selection['frames']
    if (not frames or not c <= frames[0] <= frames[-1] <= d
            or any(f <= hit for f in frames)
            or any(x >= y for x, y in zip(frames, frames[1:]))
            or abs(selection['contact_time_s']-times[hit]) > 1e-8):
        return reject(audit['reason'])
    if not observed[frames].all():
        return reject('unobserved_boundary_flight')
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    if not any(first <= frames[0] <= frames[-1] <= last for first, last in spans):
        return reject('identity_or_cut_boundary')
    matching = [e for e in events if e['frame'] == hit and e['type'] == 'hit']
    if len(matching) != 1:
        return reject(audit['reason'])
    event = matching[0]
    radius = max(5, round(.16*track['fps']))
    first, last = hit-radius, hit+radius
    if (not a <= first or not last <= d
            or any(first < cut <= frames[-1] for cut in bounded['break_frames'])
            or any(e is not event and first < e['frame'] < last for e in events)):
        return reject(audit['reason'])
    support = racket_support({**bounded, 'segments': [[a, d]]}, event, pframes, stride,
                             service_geometry=service_geometry)
    if support is None:
        return reject(audit['reason'])
    pid = support['poses'][0]['pid']
    if event.get('player_id') is not None and event['player_id'] != pid:
        return reject('boundary_player_conflict')
    incoming = support['fits'][0]['frames']
    t = times[incoming]-times[hit]
    design = np.column_stack([np.ones(len(t)), t, t*t])
    coefficients = np.linalg.lstsq(design, pixels[incoming], rcond=None)[0]
    allowance = min(.04, float(times[frames[0]]-times[hit]))
    requested = np.linspace(0., allowance, 17)
    path = simulate_flight(requested, result['p0'], result['v0'],
                           result.get('drag_coefficient', .018))
    projected = cv2.projectPoints(path, np.asarray(calibration['rvec'], float),
        np.asarray(calibration['tvec'], float), np.asarray(calibration['camera_matrix'], float),
        np.asarray(calibration.get('dist_coeffs', [0.]*5), float))[0].reshape(-1, 2)
    incoming_xy = np.column_stack([np.ones(len(requested)), requested, requested**2])@coefficients
    if not np.isfinite(projected).all():
        return reject('nonfinite_boundary_projection')
    errors = np.linalg.norm(projected-incoming_xy, axis=1)
    best = int(np.argmin(errors))
    tolerance = 12.*track['width']/1920.
    audit.update(checked=True, reason=None, original_segments=[[a,b],[c,d]],
        support=support, player_id=pid, forward_time_allowance_s=allowance,
        meeting_time_offset_s=float(requested[best]), miss_px=float(errors[best]),
        tolerance_px=tolerance, projected_physics_xy=projected[best].tolist(),
        extrapolated_incoming_xy=incoming_xy[best].tolist(),
        observed_contact_xy=pixels[hit].tolist(),
        observed_support=[dict(frame=f, time_s=float(times[f]), xy=pixels[f].tolist())
                          for f in range(first, last+1)])
    if errors[best] > tolerance:
        return reject('inconsistent_boundary_launch')
    return result


def fit_with_boundary_context(track, selection, event, events, pframes, stride, calibration, spec,
                              *, experimental_service_boundaries=False):
    """Apply the boundary check to the base and every launch-sensitivity fit.

Existing observation recovery and physical gates run first. A rejected fit is
never rescued. This opt-in offline helper does not publish a production speed.
    """
    original = fit_with_crop_context(track, selection, event, pframes, stride, calibration, spec)
    if (adjacent_contact_segments(track, selection['hit_frame']) is None
            or original['result'].get('speed_kmh') is None):
        return original
    chosen = original['selection']
    def validate(t, s, r, cal):
        return validate_boundary_launch(t, s, r, cal, events, pframes, stride,
            service_geometry=(spec.length/2, spec.serve_min_from_net)
            if experimental_service_boundaries and spec.serve_min_from_net is not None else None)
    result = fit_with_launch_stability(track, chosen, calibration, spec, launch_validator=validate)
    return {**original, 'result': result, 'pre_boundary_result': original['result']}
