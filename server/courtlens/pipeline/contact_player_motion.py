"""Short, bracketed player motion for inferred image-space contacts.

The result is context, never a player observation, ball observation or event.
Native joint peaks are retained at both endpoints, not interpolated into a new
confidence. Anonymous detections acquire only a local endpoint association.
"""
import numpy as np

from courtlens.pipeline.calibration_player_recovery import _iou
from courtlens.pipeline.receiver_return_contacts import _person


def racket_support_at_time(pframes, timestamps, time_s, point, spec, *, break_frames=()):
    """Return unique wrist/ankle support, or abstain on missing/ambiguous context.

    Use the immediately bracketing sampled frames, including empty/weak samples;
    never search past a failed observation. All four court players must have a
    unique geometric association. This deliberately conservative diagnostic does
    not extrapolate, interpolate across cuts, or infer persistent player IDs.
    """
    times = np.asarray(timestamps, float)
    xy = np.asarray(point, float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('timestamps must be finite and increase strictly')
    if not np.isfinite(time_s) or xy.shape != (2,) or not np.isfinite(xy).all():
        return None
    frames = sorted(pframes)
    if (not frames or any(isinstance(f, bool) or not isinstance(f, int)
                          or not 0 <= f < len(times) for f in frames)):
        return None
    i = int(np.searchsorted(times[frames], time_s))
    if i < len(frames) and times[frames[i]] == time_s:
        a = b = frames[i]
    elif i == 0 or i == len(frames):
        return None
    else:
        a, b = frames[i-1:i+1]
    dt = float(times[b]-times[a])
    if dt > .12 + 1e-10 or any(a < f <= b for f in break_frames):
        return None
    weight = float((time_s-times[a])/dt) if dt else 0.

    def usable(rows):
        result = []
        for index, p in enumerate(rows):
            try:
                valid = _person(p, spec)
            except (TypeError, ValueError):
                valid = False
            if valid:
                result.append((index, p))
        return result

    left, right = usable(pframes[a]), usable(pframes[b])
    if len(left) != 4 or len(right) != 4:
        return None
    # Duplicate IDs or multiple geometric matches must not be resolved by list
    # order, nearest distance, or whichever association passes the wrist check.
    for side in (left, right):
        ids = [p['pid'] for _, p in side if p.get('pid')]
        if len(ids) != len(set(ids)):
            return None
    matches = []
    for li, p in left:
        candidates = []
        for ri, q in right:
            if p.get('pid') != q.get('pid'):
                continue
            heights = [r['box'][3]-r['box'][1] for r in (p, q)]
            if (_iou(p['box'], q['box']) >= .3
                    and max(heights)/min(heights) <= 1.5
                    and np.linalg.norm(np.asarray(p['feet_court'])-q['feet_court']) <= .15+12*dt):
                candidates.append((ri, q))
        if len(candidates) != 1:
            return None
        matches.append((li, p, *candidates[0]))
    if len({ri for _, _, ri, _ in matches}) != 4:
        return None

    near = []
    for li, p, ri, q in matches:
        kp, kq = np.asarray(p['kps']), np.asarray(q['kps'])
        wrists = [j for j in (9, 10) if min(kp[j, 2], kq[j, 2]) >= .7]
        if not wrists:
            return None
        box = (1-weight)*np.asarray(p['box'])+weight*np.asarray(q['box'])
        height = box[3]-box[1]
        joints = (1-weight)*kp[:, :2]+weight*kq[:, :2]
        distances = {j: float(np.linalg.norm(joints[j]-xy)/height) for j in wrists}
        if min(distances.values()) > .35:
            continue
        ankles_ok = min(kp[15:17, 2].min(), kq[15:17, 2].min()) >= .7
        clearance = float((joints[15:17, 1].min()-xy[1])/height) if ankles_ok else None
        near.append(dict(source='inferred_player_context' if a != b else 'observed_player_context',
            frame_pair=[a, b], detection_indices=[li, ri], player_id=p.get('pid'),
            time_s=float(time_s), interpolation_weight=weight,
            inferred_image_xy=xy.tolist(), wrist_indices=wrists,
            wrist_distances_body_heights=distances,
            wrist_endpoint_peaks={j: [float(kp[j, 2]), float(kq[j, 2])] for j in wrists},
            ankle_clearance_body_heights=clearance,
            ankle_endpoint_peaks=[kp[15:17, 2].tolist(), kq[15:17, 2].tolist()],
            endpoint_boxes=[p['box'], q['box']], event_type=None, metric_speed_kmh=None))
    if (len(near) != 1 or near[0]['ankle_clearance_body_heights'] is None
            or near[0]['ankle_clearance_body_heights'] < .2):
        return None
    return near[0]


def joint_racket_support(pframes, timestamps, hypotheses, spec, *, break_frames=()):
    """Require every supplied branch/omission variant to support the same player.

    Anonymous association is limited to one common pair of source frames. A
    wider timing interval needs independently established identity continuity.
    Caller must supply all admissible hypotheses, including unfavourable ones.
    """
    if not hypotheses or any(not h.get('variants') for h in hypotheses):
        return None
    checks = []
    for hi, hypothesis in enumerate(hypotheses):
        for vi, variant in enumerate(hypothesis['variants']):
            support = racket_support_at_time(pframes, timestamps, variant['time_s'],
                variant['inferred_image_xy'], spec, break_frames=break_frames)
            if support is None:
                return None
            checks.append(dict(hypothesis=hi, variant=vi, **support))
    identities = {(tuple(c['frame_pair']), tuple(c['detection_indices']), c['player_id']) for c in checks}
    if len(identities) != 1:
        return None
    return dict(checks=checks, source='inferred_player_context',
                event_type=None, metric_speed_kmh=None,
                reason='all_curve_variants_at_one_bracketed_player_wrist')
