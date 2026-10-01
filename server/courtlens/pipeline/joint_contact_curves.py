"""Experimental image-space contact timing; no event typing or metric speed.

The caller supplies two candidate observation branches and must resolve object
identity and competing events separately. An image intersection alone is not a
racket contact. No fitted position becomes a detector observation.
"""
import numpy as np
from numpy.polynomial import polynomial as poly

from courtlens.pipeline.trajectory import observation_spans, track_observations


def _arc(times, pixels, frames, origin):
    dt = times[frames] - origin
    design = np.column_stack([np.ones(len(dt)), dt, dt*dt])
    coef = np.linalg.lstsq(design, pixels[frames], rcond=None)[0]
    errors = np.linalg.norm(design@coef-pixels[frames], axis=1)
    return coef, dict(frames=list(frames), rms_px=float(np.sqrt(np.mean(errors**2))),
                      max_error_px=float(errors.max()))


def _meeting(incoming, outgoing, low, high, scale):
    """Inspect every stationary separation, rather than one optimizer basin."""
    delta = incoming-outgoing
    squared = poly.polyadd(poly.polymul(delta[:, 0], delta[:, 0]),
                           poly.polymul(delta[:, 1], delta[:, 1]))
    derivative = poly.polyder(squared)
    roots = poly.polyroots(derivative)
    minima = [float(r.real) for r in roots if abs(r.imag) < 1e-8
              and low < r.real < high
              and poly.polyval(r.real, poly.polyder(derivative)) > 0]
    def separation(t):
        return float(np.linalg.norm(np.array([1., t, t*t])@delta))
    supported = [t for t in minima if separation(t) <= 3*scale]
    if len(supported) != 1:
        return None
    t = supported[0]
    # A boundary minimum cannot be made into a resolved interior contact.
    if min(separation(low), separation(high)) <= separation(t)+scale:
        return None
    point = np.array([1., t, t*t])@(incoming+outgoing)/2
    vi, vo = incoming[1]+2*t*incoming[2], outgoing[1]+2*t*outgoing[2]
    ni, no = np.linalg.norm(vi), np.linalg.norm(vo)
    if min(ni, no) < 96*scale or np.linalg.norm(vo-vi) < 192*scale:
        return None
    angle = float(np.degrees(np.arccos(np.clip(vi@vo/(ni*no), -1, 1))))
    if angle < 30:
        return None
    return dict(offset_s=t, separation_px=separation(t), inferred_image_xy=point.tolist(),
                incoming_velocity_px_s=vi.tolist(), outgoing_velocity_px_s=vo.tolist(),
                angle_degrees=angle)


def fit_joint_image_contact(track, before, after, protected_frames=()):
    """Require six omission fits to agree across a short observation gap.

    Incoming full/suffix and outgoing full/suffix/prefix fits retain at least
    four actual observations each. Extrapolation is bounded to 0.20 seconds on
    either side. Half-frame timing spread at 25 fps is a development tolerance,
    not a calibrated uncertainty interval. Candidate branch selection is an
    explicit caller input, never a search through annotation coordinates.
    """
    if not track.get('points_raw') or track.get('accepted') is None:
        return None
    times, pixels, observed = track_observations(track)
    if (len(before) < 5 or len(after) < 5
            or any(not isinstance(f, (int, np.integer)) for f in before+after)
            or any(b <= a for a, b in zip(before+after, (before+after)[1:]))
            or before[0] < 0 or after[-1] >= len(times)):
        return None
    selected = before+after
    if not observed[selected].all():
        return None
    scale = float(track['width'])/1920
    if not np.isfinite(scale) or scale <= 0:
        return None
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    if (not any(a <= before[0] and after[-1] <= b
                for a, b in observation_spans(bounded, len(times)))
            or any(before[0] <= f <= after[-1] for f in protected_frames)):
        return None
    origin = times[before[-1]]
    variants = []
    for incoming_frames in (before, before[1:]):
        for outgoing_frames in (after, after[1:], after[:-1]):
            if any(np.ptp(times[fs]) < .12-1e-8 or np.ptp(times[fs]) > .6
                   or np.max(np.diff(times[fs])) > .12+1e-8
                   for fs in (incoming_frames, outgoing_frames)):
                return None
            ci, incoming = _arc(times, pixels, incoming_frames, origin)
            co, outgoing = _arc(times, pixels, outgoing_frames, origin)
            if any(a['rms_px'] > 1.5*scale or a['max_error_px'] > 3*scale
                   for a in (incoming, outgoing)):
                return None
            left, right = times[incoming_frames[-1]], times[outgoing_frames[0]]
            if right-left > .32+1e-8:
                return None
            low = max(left, right-.20)-origin
            high = min(right, left+.20)-origin
            if high <= low:
                return None
            meeting = _meeting(ci, co, low, high, scale)
            if meeting is None:
                return None
            variants.append(dict(incoming=incoming, outgoing=outgoing,
                                 time_s=origin+meeting['offset_s'], **meeting))
    contact_times = np.array([v['time_s'] for v in variants])
    points = np.array([v['inferred_image_xy'] for v in variants])
    diameter = float(np.linalg.norm(points[:, None]-points[None, :], axis=2).max())
    if np.ptp(contact_times) > .02+1e-8 or diameter > 5*scale:
        return None
    return dict(time_s=float(contact_times.mean()), time_spread_s=float(np.ptp(contact_times)),
                inferred_image_xy=points.mean(axis=0).tolist(), point_spread_px=diameter,
                variants=variants, evidence='stable_candidate_image_curve_meeting',
                event_type=None, metric_speed_kmh=None)
