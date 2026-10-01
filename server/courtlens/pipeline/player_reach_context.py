"""Observed player context for a possible contact during a ball-detection gap.

This supplies a moving region, not a measured ball position or event. Its radius
is a caller-supplied reach/error assumption; it is never a confidence interval.
"""
import numpy as np

from courtlens.pipeline.calibration_player_recovery import _iou


def _feet_usable(person, spec):
    try:
        box = np.asarray(person.get('box'), float)
        feet = np.asarray(person.get('feet_court'), float)
        joints = np.asarray(person.get('kps'), float)
        return (box.shape == (4,) and np.isfinite(box).all()
                and np.all(box[2:] > box[:2])
                and feet.shape == (2,) and np.isfinite(feet).all()
                and 0 < feet[0] < spec.width and 0 < feet[1] < spec.length
                and .7 <= person.get('conf', 0) <= 1
                and joints.shape == (17, 3) and np.isfinite(joints).all()
                and np.all(joints[:, 2] >= 0)
                and np.min(joints[15:17, 2]) >= .7)
    except (TypeError, ValueError, AttributeError):
        return False


def player_reach_context(pframes, timestamps, time_interval, player_id, spec, *, break_frames=()):
    """Require uninterrupted, unambiguous source detections through an interval.

    Use immediate bracketing samples, including empty or weak samples. Verify
    the named player's geometric association in both directions; never assign
    an ID or recover a missing detection from a more distant sample. Foot
    positions come from ground-projected person boxes; reliable ankle joints
    support the detection but are not substituted as new ground observations.
    Wrist/contact support remains a separate requirement for downstream use.
    """
    times = np.asarray(timestamps, float)
    interval = np.asarray(time_interval, float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('timestamps must be finite and increase strictly')
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[1] < interval[0]:
        raise ValueError('contact interval must be finite and ordered')
    if not isinstance(player_id, str) or not player_id:
        return None
    frames = list(pframes)
    if (not frames or any(isinstance(f, bool) or not isinstance(f, int)
                          or not 0 <= f < len(times) for f in frames)):
        return None
    frames.sort()
    first = int(np.searchsorted(times[frames], interval[0], side='right')) - 1
    last = int(np.searchsorted(times[frames], interval[1], side='left'))
    if first < 0 or last >= len(frames):
        return None
    chosen = frames[first:last+1]
    if (np.any(np.diff(times[chosen]) > .12 + 1e-8)
            or any(chosen[0] < f <= chosen[-1] for f in break_frames)):
        return None
    rows = []
    for frame in chosen:
        people = pframes[frame]
        if not isinstance(people, list) or any(not isinstance(p, dict) for p in people):
            return None
        matches = [(i, p) for i, p in enumerate(people) if p.get('pid') == player_id]
        if len(matches) != 1 or not _feet_usable(matches[0][1], spec):
            return None
        rows.append((frame, *matches[0]))

    def compatible(p, q, dt):
        heights = [r['box'][3]-r['box'][1] for r in (p, q)]
        return (_iou(p['box'], q['box']) >= .3
                and max(heights)/min(heights) <= 1.5
                and np.linalg.norm(np.asarray(p['feet_court'])-q['feet_court']) <= .15 + 12*dt)

    for (a, ai, p), (b, bi, q) in zip(rows, rows[1:]):
        dt = times[b]-times[a]
        forward = [i for i, r in enumerate(pframes[b])
                   if _feet_usable(r, spec) and compatible(p, r, dt)]
        backward = [i for i, r in enumerate(pframes[a])
                    if _feet_usable(r, spec) and compatible(r, q, dt)]
        if forward != [bi] or backward != [ai]:
            return None
    return dict(source='observed_player_region_context', player_id=player_id,
        time_interval=interval.tolist(), frames=chosen,
        times_s=times[chosen].tolist(), detection_indices=[i for _, i, _ in rows],
        feet_court=[list(p['feet_court']) for _, _, p in rows],
        boxes=[list(p['box']) for _, _, p in rows],
        ankle_endpoint_peaks=[np.asarray(p['kps'])[15:17, 2].tolist() for _, _, p in rows],
        event_type=None, metric_speed_kmh=None)


def inferred_feet_at(context, time_s):
    """Interpolate context only within its requested interval; never extrapolate."""
    lo, hi = context['time_interval']
    if not np.isfinite(time_s) or not lo <= time_s <= hi:
        raise ValueError('time lies outside the supported contact interval')
    times = np.asarray(context['times_s'], float)
    feet = np.asarray(context['feet_court'], float)
    return np.array([np.interp(time_s, times, feet[:, j]) for j in (0, 1)])


def reach_region_excess(context, time_s, point_xy, radius_m):
    """Distance outside the moving horizontal disk; all interior points cost zero."""
    xy = np.asarray(point_xy, float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError('contact point must be a finite court-plane pair')
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError('reach radius must be positive and finite')
    feet = inferred_feet_at(context, time_s)
    return max(0., float(np.linalg.norm(xy-feet)) - radius_m)
