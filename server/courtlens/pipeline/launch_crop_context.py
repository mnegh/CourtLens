"""Preserve independently checked launch exclusions through a tracking replay.

Repairing one prefix observation can change the departure selector's diagnosis
of its neighbours. Keep the original detector evidence, and revalidate the
repair before reusing its selected flight. This is offline experimental logic.
"""
from copy import deepcopy

from courtlens.pipeline.departure_observations import fit_with_departure_observations
from courtlens.pipeline.flight_stability import fit_with_launch_stability
from courtlens.pipeline.launch_crop_recovery import recover_launch_observations


def recovery_context(selection, case, recovery):
    """Portable evidence, including the previous measurements and actual views."""
    return deepcopy(dict(hit_frame=selection['hit_frame'], selection=selection,
                         case=case, audit=recovery['audit']))


def revalidate(track, selection, event, pframes, stride, context):
    """Reproduce the original diagnosis and repair against current observations."""
    try:
        previous = context['selection']
        compared_previous, compared_current = previous, selection
        # A later contact can move without changing a duration-limited flight.
        # Its descriptive next_event field is not part of the fitted evidence.
        # Keep exact checking for contact-bounded or otherwise changed windows.
        if (previous.get('end_reason') == selection.get('end_reason') == 'duration_limit'
                and previous.get('frames') and selection.get('frames')
                and all(s.get('next_event') is None
                        or s['next_event']['frame'] > s['frames'][-1]
                        for s in (previous, selection))):
            compared_previous = {k: v for k, v in previous.items() if k != 'next_event'}
            compared_current = {k: v for k, v in selection.items() if k != 'next_event'}
        if compared_previous != compared_current or context['hit_frame'] != selection['hit_frame']:
            return None
        original = {**track, 'points_raw': list(track['points_raw'])}
        seen = set()
        for row in context['audit']['recovered']:
            f = row['frame']
            if (f in seen or not 0 <= f < len(original['points_raw'])
                    or original['points_raw'][f] != row['xy']):
                return None
            seen.add(f)
            original['points_raw'][f] = row['previous_xy']
        if not seen:
            return None
        recovery = recover_launch_observations(original, selection, event, pframes,
                                               stride, context['case'])
        if recovery is None or recovery['audit'] != context['audit']:
            return None
        if recovery['track']['points_raw'] != track['points_raw']:
            return None
        return recovery
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def fit_with_crop_context(track, selection, event, pframes, stride, calibration, spec):
    """Retain the recovery's unresolved exclusions, with unchanged quality gates.

Missing context uses the existing departure fitter. Stale or ambiguous context
withholds this experimental estimate rather than silently reverting to the
measurements previously excluded. Every changed flight must be explicitly stable.
    """
    contexts = [c for c in track.get('launch_crop_context', [])
                if c.get('hit_frame') == selection['hit_frame']]
    if not contexts:
        return fit_with_departure_observations(track, selection, event, pframes,
                                               stride, calibration, spec)
    recovery = (revalidate(track, selection, event, pframes, stride, contexts[0])
                if len(contexts) == 1 else None)
    if recovery is None:
        result = fit_with_launch_stability(track,
            {**selection, 'reason': 'stale_launch_crop_context'}, calibration, spec)
        return dict(selection=selection, result=result, launch_crop_recovery=None)
    result = fit_with_launch_stability(track, recovery['selection'], calibration, spec)
    if result.get('speed_kmh') is not None and result['launch_stability']['status'] != 'stable':
        result = {**result, 'candidate_kmh': result['speed_kmh'], 'speed_kmh': None,
                  'reason': 'recovered_launch_stability_unverified'}
    return dict(selection=recovery['selection'], result=result,
                launch_crop_recovery=recovery['audit'])
