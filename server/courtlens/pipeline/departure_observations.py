"""Experimental free-flight start selection from image and racket evidence.

This removes observations only from an offline fit, never from the saved track.
A smooth image arc does not establish correct ball identity or physical speed.
"""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.flight_stability import fit_with_launch_stability
from courtlens.pipeline.trajectory import observation_spans, track_observations


def propose_departure_observations(track, selection, event, pframes, stride):
    """Propose the earliest supported suffix after a racket-adjacent prefix.

    Require continuous genuine observations, one identity, an attributed nearby
    wrist, separation from that wrist, and a well-supported outgoing image arc.
    Every excluded point must disagree with the suffix extrapolation. Small
    single-point deviations and short loose-ball tracks are insufficient.
    Neither calibration, speed estimates nor reference labels enter this rule.
    Thresholds are development heuristics, not calibrated probabilities.
    """
    if (selection['reason'] or 'segments' not in track or not event.get('player_id')
            or event.get('type') != 'hit' or event['frame'] != selection['hit_frame']):
        return None
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, pixels, observed = track_observations(track)
    frames = np.asarray(selection['frames'])
    hit = selection['hit_frame']
    if (frames.ndim != 1 or frames.dtype.kind not in 'iu' or len(frames) < 10
            or not 0 <= hit < len(times) or frames[0] <= hit
            or frames[-1] >= len(times) or np.any(np.diff(frames) <= 0)):
        return None
    if abs(selection['contact_time_s']-times[hit]) > 1e-8:
        return None
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    span = next(((a, b) for a, b in observation_spans(bounded, len(times))
                 if a <= hit and frames[-1] <= b), None)
    if span is None or not observed[hit:frames[-1]+1].all():
        return None
    scale = track['width']/1920.
    player_id = event['player_id']

    def pose(frame):
        candidates = [g for g in range(max(span[0], frame-stride),
                                      min(span[1], frame+stride)+1)
                      if pframes.get(g) and abs(times[g]-times[frame]) <= .12+1e-8]
        if not candidates:
            return None
        g = min(candidates, key=lambda g: (abs(times[g]-times[frame]), g))
        matching = [p for p in pframes[g] if p.get('pid') == player_id]
        if len(matching) != 1:
            return None
        player = matching[0]
        confidence = player.get('conf', 0.)
        box = np.asarray(player.get('box', []), float)
        if (not np.isfinite(confidence) or confidence < .7 or box.shape != (4,)
                or not np.isfinite(box).all() or box[3] <= box[1]):
            return None
        distance = racket_distance(pixels[frame], player)
        if distance is None or not np.isfinite(distance):
            return None
        for other in pframes[g]:
            if other.get('pid') != player_id:
                other_distance = racket_distance(pixels[frame], other)
                if other_distance is not None and other_distance <= .3:
                    return None
        return dict(frame=int(frame), pose_frame=int(g), wrist_distance=float(distance),
                    body_height=float(box[3]-box[1]))

    contact = pose(hit)
    if contact is None or contact['wrist_distance'] > .6:
        return None
    time = times[frames]-times[hit]
    design = np.column_stack([np.ones(len(frames)), time, time*time])
    for count in range(1, len(frames)):
        suffix = frames[count:]
        if (times[suffix[0]]-times[hit] > .12+1e-8
                or times[suffix[0]]-times[frames[0]] > .08+1e-8
                or len(suffix) < 9 or np.ptp(times[suffix]) < .28-1e-8):
            break
        coefficients = np.linalg.lstsq(design[count:], pixels[suffix], rcond=None)[0]
        errors = np.linalg.norm(design@coefficients-pixels[frames], axis=1)
        rms = float(np.sqrt(np.mean(errors[count:]**2)))
        maximum = float(errors[count:].max())
        threshold = max(6.*scale, 4*rms, 2*maximum)
        if (rms > 2.*scale or maximum > 4.*scale or errors[:count].min() < threshold
                or (count == 1 and errors[0] < 12.*scale)):
            continue
        displacement = float(np.linalg.norm(pixels[suffix[-1]]-pixels[suffix[0]]))
        if displacement < .5*contact['body_height']:
            continue
        close = [pose(g) for g in frames[:count]]
        departure = [pose(g) for g in suffix[:3]]
        if any(p is None for p in close+departure):
            continue
        if (max(p['wrist_distance'] for p in close) > .35
                or min(p['wrist_distance'] for p in departure) < .25
                or departure[0]['wrist_distance']-close[-1]['wrist_distance'] < .1):
            continue
        return dict(hit_frame=int(hit), omitted_frames=frames[:count].tolist(),
                    frames=suffix.tolist(), rms_px=rms, max_error_px=maximum,
                    prefix_errors_px=errors[:count].tolist(), threshold_px=threshold,
                    displacement_px=displacement, contact=contact, close=close,
                    departure=departure, evidence='observed_image_arc_and_racket_departure')
    return None


def fit_with_departure_observations(track, selection, event, pframes, stride,
                                    calibration, spec):
    """Fit the observation-based proposal without bypassing stability checks.

    Preserve the original fit for comparison. A changed window must explicitly
    pass the existing suffix-stability check before retaining its speed. In
    particular, moving the first observation to the solver's 0.12 s limit must
    not turn a previously unstable estimate into an unchecked accepted one.
    The candidate value and its unchanged check status remain in the audit.
    """
    proposal = propose_departure_observations(track, selection, event, pframes, stride)
    original = fit_with_launch_stability(track, selection, calibration, spec)
    if proposal is None:
        return dict(selection=selection, result=original, departure_observations=None)
    times, _, _ = track_observations(track)
    selected = {**selection, 'frames': proposal['frames'],
                'duration_s': float(np.ptp(times[proposal['frames']]))}
    result = fit_with_launch_stability(track, selected, calibration, spec)
    if (result.get('speed_kmh') is not None
            and result['launch_stability']['status'] != 'stable'):
        result = {**result, 'candidate_kmh': result['speed_kmh'], 'speed_kmh': None,
                  'reason': 'departure_stability_unverified'}
    return dict(selection=selected, result=result, departure_observations=proposal,
                original_selection=selection, original_result=original)
