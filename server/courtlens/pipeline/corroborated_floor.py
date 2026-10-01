"""Experimental floor typing using rejected incoming detector observations."""
import numpy as np

from courtlens.pipeline.contact_context import resolve_floor_hits
from courtlens.pipeline.trajectory import observation_spans


def retype_corroborated_floors(events, track, candidates, pframes, stride, mapper, spec):
    """Corroborate missing incoming samples without repairing the saved track.

    A tracker can follow footwear, miss the ball's approach, then reacquire at a
    floor bounce. Require unique raw candidates for the missing incoming samples,
    an observed contact and smooth departure, and the existing wrist-separated
    floor test. At most two candidates supply evidence; accepted observations
    are never replaced. Two touching tracker segments may supply the two sides
    only when their boundary is immediately after the contact. Explicit camera
    and identity breaks remain absolute barriers. This temporary event evidence
    does not merge speed intervals or insert ball observations into the track.
    """
    if mapper is None or candidates is None or track.get('accepted') is None or not pframes:
        return []
    points = track.get('points_raw') or track['points']
    accepted = track['accepted']
    fps, scale = track['fps'], track['width']/1920.
    step, count = max(1, round(.04*fps)), max(5, round(.2*fps))
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(points))
    changes = []
    for event in events:
        if event['type'] != 'hit' or event.get('source', 'auto') != 'auto':
            continue
        f = event['frame']; first, end = f-2*step, f+count-1
        span = next(((a, b) for a, b in spans if a <= first and end <= b), None)
        bridge = None
        if span is None:
            before = next(((a, b) for a, b in spans if a <= first and b == f), None)
            after = next(((a, b) for a, b in spans if a == f+1 and end <= b), None)
            if (before is None or after is None
                    or any(first < cut <= end for cut in bounded['break_frames'])):
                continue
            span, bridge = (before[0], after[1]), [list(before), list(after)]
        if not all(accepted[g] and points[g] is not None and np.isfinite(points[g]).all()
                   for g in range(f, end+1)):
            continue
        xy = np.asarray(points[f:end+1], float)
        times = np.arange(count)/fps
        design = np.column_stack([np.ones(count), times, times*times])
        errors = np.linalg.norm(design@np.linalg.lstsq(design, xy, rcond=None)[0]-xy, axis=1)
        rms, maximum = float(np.sqrt(np.mean(errors**2))), float(errors.max())
        if rms > 2*scale or maximum > 4*scale:
            continue
        missing = [g for g in (first, f-step) if not accepted[g]]
        if not missing or any(other is not event and first <= other['frame'] <= end for other in events):
            continue
        evidence = []
        for g in missing:
            raw = candidates[g] if g < len(candidates) else []
            choices = [c for c in raw if len(c) >= 3 and np.isfinite(c[:3]).all() and c[2] >= .6]
            if len(choices) != 1:
                break
            evidence.append(dict(frame=g, xy=list(choices[0][:2]), confidence=choices[0][2]))
        if len(evidence) != len(missing):
            continue
        temporary_points, temporary_accepted = list(points), list(accepted)
        for row in evidence:
            temporary_points[row['frame']] = row['xy']
            temporary_accepted[row['frame']] = True
        temporary = {**bounded, 'points_raw': temporary_points, 'accepted': temporary_accepted}
        if bridge:
            temporary['segments'] = [span]
        proposal = dict(event)
        neighbors = [dict(other, source='manual') for other in events if other is not event]
        audit = resolve_floor_hits(neighbors+[proposal], temporary, pframes, stride, mapper, spec)
        # Retyping only: don't use corroboration to move event timestamps.
        if not audit or proposal['frame'] != f:
            continue
        floor = audit[0]
        changes.append(dict(frame=f, previous_event=dict(event), from_type='hit', to_type='floor_bounce',
            reason='raw_candidates_corroborate_floor_reversal', source='inferred',
            floor_test_reason=floor['reason'], contact_evidence_frames=floor['observed_frames'],
            corroborating_candidates=evidence, event_only_contact_bridge=bridge,
            outgoing_observed_frames=list(range(f, end+1)), outgoing_rms_px=rms,
            outgoing_max_error_px=maximum, nearest_wrist_body_heights=floor['nearest_wrist_body_heights']))
        event.clear(); event.update(proposal)
    return changes
