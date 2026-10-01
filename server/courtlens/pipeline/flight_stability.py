"""Offline speed fitting with an explicit launch-observation sensitivity check.

Short suffix fits test the influence of contact-adjacent observations. They are
diagnostics, not permission to choose the prettiest fit or inferred ball points.
Stable image fits can still have wrong depth, calibration, or contact boundaries.
"""
import numpy as np

from courtlens.models_ml.flight import DEFAULT_DRAG, fit_flight
from courtlens.pipeline.flight_selection import validate_launch_continuity
from courtlens.pipeline.trajectory import observation_spans, track_observations


def fit_with_launch_stability(track, selection, calibration, spec, *, drag=DEFAULT_DRAG,
                              launch_validator=None):
    """Fit a selected observed flight and audit short launch-prefix omissions.

    Keep contact time, final frame, calibration and physics fixed. Try each
    supported suffix starting no later than 0.12 s after contact and no more
    than 0.08 s after the original first observation. Every fit requires the
    solver's original observation count, duration and launch-continuity checks.
    A spread exceeding max(10 km/h, 25% of the base estimate) rejects the base
    speed; it never substitutes one of the suffix fits. This engineering
    tolerance is not a calibrated confidence interval or accuracy guarantee.
    """
    audit = dict(checked=False, status='not_checked', reason=None, alternatives=[],
                 speed_range_kmh=None, spread_kmh=None, tolerance_kmh=None)
    if selection['reason']:
        audit['reason'] = 'base_selection_rejected'
        return dict(speed_kmh=None, reason=selection['reason'], launch_stability=audit)
    times, pixels, observed = track_observations(track)
    frames = np.asarray(selection['frames'])
    if (frames.ndim != 1 or frames.dtype.kind not in 'iu' or len(frames) < 8
            or np.any(np.diff(frames) <= 0) or frames[0] < 0 or frames[-1] >= len(times)):
        raise ValueError('ordered observed flight frames required')
    if not observed[frames].all():
        raise ValueError('flight includes unobserved points')
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    span = next(((a, b) for a, b in observation_spans(bounded, len(times))
                 if a <= frames[0] and frames[-1] <= b), None)
    if span is None:
        audit['reason'] = 'identity_or_cut_boundary'
        return dict(speed_kmh=None, reason=audit['reason'], launch_stability=audit)
    contact = selection['contact_time_s']
    # Use independently bounded support for the launch check too.
    bounded_selection = {**selection, 'span': list(span)}

    def fit(fs):
        chosen = {**bounded_selection, 'frames': fs.tolist(),
                  'duration_s': float(np.ptp(times[fs]))}
        result = fit_flight(times[fs], pixels[fs], calibration, spec,
                            contact_time=contact, drag=drag)
        result = validate_launch_continuity(bounded, chosen, result, calibration)
        if launch_validator is not None:
            result = launch_validator(bounded, chosen, result, calibration)
        return result

    base = fit(frames)
    base['launch_stability'] = audit
    if base.get('speed_kmh') is None:
        audit['reason'] = 'base_fit_rejected'
        return base
    speeds = [base['speed_kmh']]
    for offset in range(1, len(frames)):
        suffix = frames[offset:]
        if (times[suffix[0]]-contact > .12+1e-8
                or times[suffix[0]]-times[frames[0]] > .08+1e-8):
            break
        if len(suffix) < 8 or np.ptp(times[suffix]) < .24-1e-8:
            break
        result = fit(suffix)
        audit['alternatives'].append(dict(
            omitted_frames=frames[:offset].tolist(), frames=suffix.tolist(),
            speed_kmh=result.get('speed_kmh'), candidate_kmh=result.get('candidate_kmh'),
            reason=result.get('reason'), rms_px=result.get('rms_px'),
            launch_continuity=result.get('launch_continuity'),
            **({'boundary_launch': result['boundary_launch']}
               if 'boundary_launch' in result else {})))
        if result.get('speed_kmh') is not None:
            speeds.append(result['speed_kmh'])
    if not audit['alternatives']:
        audit['reason'] = 'insufficient_suffix_support'
        return base
    audit['checked'] = True
    audit['tolerance_kmh'] = max(10., .25*base['speed_kmh'])
    audit['speed_range_kmh'] = [float(min(speeds)), float(max(speeds))]
    audit['spread_kmh'] = float(np.ptp(speeds))
    if audit['spread_kmh'] > audit['tolerance_kmh']:
        audit.update(status='unstable', reason='launch_observation_sensitivity')
        base.update(speed_kmh=None, reason=audit['reason'])
    elif len(speeds) != len(audit['alternatives'])+1:
        audit.update(status='inconclusive', reason='suffix_fit_rejected')
    else:
        audit.update(status='stable')
    return base
