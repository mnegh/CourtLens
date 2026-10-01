"""Offline selection of observed outgoing intervals for physics fitting.

Event boundaries are hypotheses, not physical anchors. This selector never
turns an automatic floor/wall label into a depth constraint, never joins track
identities, and does not publish speeds. Missing contacts can still contaminate
an interval: source-video boundary audits remain necessary.
"""
import numpy as np
import cv2

from courtlens.models_ml.flight import simulate_flight
from courtlens.pipeline.trajectory import observation_spans, track_observations

CONTACT_TYPES = {'hit', 'floor_bounce', 'wall_bounce', 'net_contact'}


def select_flights(track, events, *, max_duration_s=.65, contact_guard_s=.04,
                   max_gap_s=.12):
    """Select one interval per hit, strictly between supplied event boundaries.

    Use actual timestamps, accepted observations and the first outgoing identity.
    A short guard at each contact avoids treating the contact image as free flight.
    It is an engineering assumption, not an inferred event-uncertainty interval.
    Any supplied contact (including weak automatic ones) terminates support.
    A cut during a gap terminates it too; do not leap to a post-cut identity.
    """
    if (not np.isfinite([max_duration_s, contact_guard_s, max_gap_s]).all()
            or not 0 < max_duration_s <= 2.4 or not 0 <= contact_guard_s <= .12
            or not 0 < max_gap_s <= .12):
        raise ValueError('invalid flight selection durations')
    times, _, observed = track_observations(track)
    spans = observation_spans(track, len(times))
    ordered = []
    for event in events:
        if event['type'] not in CONTACT_TYPES:
            continue
        frame = event['frame']
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(times):
            raise ValueError('contact frame outside track')
        ordered.append({**event, 't': float(times[frame])})
    ordered.sort(key=lambda e: (e['frame'], e['type']))
    cuts = sorted({int(f) for f in track.get('break_frames', []) if 0 < f < len(times)})
    flights = []
    for hit in (e for e in ordered if e['type'] == 'hit'):
        f, ct = hit['frame'], hit['t']
        result = {'hit_frame': int(f), 'contact_time_s': ct, 'source': hit.get('source'),
                  'frames': [], 'reason': None, 'end_reason': None,
                  'next_event': None, 'span': None}
        competing = [e for e in ordered if e['frame'] == f and e['type'] != 'hit']
        if competing:
            result['reason'] = 'conflicting_contact_types'
            flights.append(result)
            continue
        future = next((e for e in ordered if e['frame'] > f), None)
        end = ct+max_duration_s
        end_reason = 'duration_limit'
        if future is not None:
            result['next_event'] = {'frame': future['frame'], 'type': future['type'], 'source': future.get('source')}
            if future['t']-contact_guard_s <= end:
                end = future['t']-contact_guard_s
                end_reason = 'contact_guard'
        cut = next((c for c in cuts if c > f), None)
        if cut is not None and times[cut] <= end:
            end, end_reason = float(times[cut]), 'camera_cut'
        earliest = ct+contact_guard_s
        # Strictly after the hit and before the end; include the initial guard
        # boundary itself. Real samples, never interpolated positions.
        possible = np.flatnonzero(observed & (times >= earliest-1e-8)
                                  & (times > ct+1e-8) & (times < end-1e-8))
        # Never start on a cut after the hit, even if that cut is beyond the
        # current contact-guard bound or exactly at the first observed frame.
        if cut is not None:
            possible = possible[possible < cut]
        span = next(((a, b) for a, b in spans if len(possible) and a <= possible[0] <= b), None)
        if span is None:
            result['reason'] = 'no_outgoing_identity'
        elif times[possible[0]]-ct > max_gap_s+1e-8:
            result['reason'] = 'contact_occluded'
        else:
            a, b = span
            result['span'] = [int(a), int(b)]
            selected = possible[(possible >= a) & (possible <= b)]
            if times[b] < end-1e-8:
                end_reason = 'identity_end'
            gaps = np.flatnonzero(np.diff(times[selected]) > max_gap_s+1e-8)
            if len(gaps):
                selected = selected[:gaps[0]+1]
                end_reason = 'observation_gap'
            result['frames'] = selected.tolist()
            if len(selected) < 8 or np.ptp(times[selected]) < .24-1e-8:
                result['reason'] = 'insufficient_flight_support'
        result['end_reason'] = end_reason
        result['duration_s'] = float(np.ptp(times[result['frames']])) if result['frames'] else 0.
        flights.append(result)
    return flights


def validate_launch_continuity(track, selection, result, calibration):
    """Check a fitted outgoing path can meet the observed pre-impact ball.

    A short forward time interval permits between-frame contact; incoming image
    motion widens the location tolerance. An identity jump onto a racket/blob
    can fit the later observations while missing the actual launch completely.
    Missing or cross-identity contact support is left explicitly unchecked.
    This is an offline rejection check, not proof of a correct ball or hit.
    """
    result = dict(result)
    if result.get('speed_kmh') is None:
        return result
    times, pixels, observed = track_observations(track)
    f = selection['hit_frame']
    span = selection['span']
    audit = {'checked': False, 'reason': 'insufficient_contact_observations'}
    result['launch_continuity'] = audit
    if span is None or not span[0] <= f <= span[1] or not observed[f]:
        return result
    before = np.flatnonzero(observed & (times >= times[f]-.12-1e-8)
                            & (np.arange(len(times)) >= span[0]) & (times <= times[f]))
    if len(before) < 3:
        return result
    incoming_speed = float(np.max(np.linalg.norm(np.diff(pixels[before], axis=0), axis=1)/np.diff(times[before])))
    first = selection['frames'][0]
    uncertainty = min(.04, float(times[first]-times[f]))
    requested = np.linspace(0., uncertainty, 17)
    path = simulate_flight(requested, result['p0'], result['v0'], result.get('drag_coefficient', .018))
    projected = cv2.projectPoints(path, np.asarray(calibration['rvec'], float),
        np.asarray(calibration['tvec'], float), np.asarray(calibration['camera_matrix'], float),
        np.asarray(calibration.get('dist_coeffs', [0.]*5), float))[0].reshape(-1, 2)
    miss = float(np.min(np.linalg.norm(projected-pixels[f], axis=1)))
    tolerance = 12.*track['width']/1920.+uncertainty*incoming_speed
    audit.update(checked=True, reason=None, observed_contact_frame=f,
                 forward_time_allowance_s=uncertainty, incoming_frames=before.tolist(),
                 miss_px=miss, tolerance_px=tolerance)
    if miss > tolerance:
        result['speed_kmh'] = None
        result['reason'] = 'inconsistent_launch_location'
        audit['reason'] = result['reason']
    return result
