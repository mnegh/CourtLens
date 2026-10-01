"""Suppress weak wall hypotheses on fully observed smooth image apexes.

Ground-homography velocity reversal can be caused by airborne projection. A ray
intersecting a wall is not evidence that the ball reached it. This narrow veto
requires continuous observed image motion; it does not infer a 3D location or
suppress strongly scored, audio-boosted or manually reviewed contacts.
"""
import numpy as np
from courtlens.pipeline.trajectory import observation_spans


def filter_smooth_wall_apexes(events, track):
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None:
        return events, []
    fps, scale = float(track['fps']), float(track['width'])/1920.
    radius = max(4, round(.16*fps))
    spans = observation_spans(track, len(points))
    kept, audit = [], []
    for event in events:
        f = event['frame']
        confidence = event.get('confidence')
        if (event['type'] != 'wall_bounce' or event.get('source', 'auto') != 'auto'
                or confidence is None or not np.isfinite(confidence) or confidence > .7):
            kept.append(event)
            continue
        span = next(((a, b) for a, b in spans if a <= f-radius and b >= f+radius), None)
        if span is None:
            kept.append(event)
            continue
        frames = np.arange(f-radius, f+radius+1)
        if not all(accepted[g] and points[g] is not None for g in frames):
            kept.append(event)
            continue
        xy = np.array([points[g] for g in frames], dtype=float)
        if not np.isfinite(xy).all():
            kept.append(event)
            continue
        incoming, outgoing = xy[radius]-xy[0], xy[-1]-xy[radius]
        # Only rising-to-falling image extrema with horizontal continuation.
        # Floor-like downward-to-upward reversals and side reversals stay intact.
        if not (incoming[1] < -2*scale and outgoing[1] > 2*scale
                and incoming[0]*outgoing[0] > 0
                and min(np.linalg.norm(incoming), np.linalg.norm(outgoing)) >= 8*scale):
            kept.append(event)
            continue
        t = (frames-f)/fps
        design = np.column_stack([np.ones(len(t)), t, t*t, t*t*t])
        fit = design@np.linalg.lstsq(design, xy, rcond=None)[0]
        errors = np.linalg.norm(xy-fit, axis=1)
        rms, maximum = float(np.sqrt(np.mean(errors**2))), float(errors.max())
        def velocity(mask):
            ts = t[mask]
            a = np.column_stack([np.ones(len(ts)), ts, ts*ts])
            return np.linalg.lstsq(a, xy[mask], rcond=None)[0][1]
        before, after = velocity(t <= 0), velocity(t >= 0)
        jump = float(np.linalg.norm(before-after)/max(np.linalg.norm(before), np.linalg.norm(after), 1e-8))
        if rms > 1.5*scale or maximum > 3*scale or jump > .25:
            kept.append(event)
            continue
        audit.append({'frame': f, 'type': 'wall_bounce', 'action': 'suppressed',
                      'source': 'inferred', 'reason': 'smooth_observed_image_apex',
                      'original_confidence': confidence, 'observed_frames': frames.tolist(),
                      'rms_px': rms, 'max_error_px': maximum, 'relative_velocity_jump': jump})
    return kept, audit
