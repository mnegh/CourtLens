"""Experimental repair of short stale tracks using overlapping crop inferences."""
import numpy as np

from courtlens.pipeline.trajectory import observation_spans


def _stable_candidate(frame, views, crop, scale, minimum_score=.5):
    if len(views) != 3 or {v['position'] for v in views} != {0, 1, 2}:
        return None
    if any(v['window_start'] != frame-v['position'] for v in views):
        return None
    if any(not v['crop'] or v['crop'][0][2] < minimum_score for v in views):
        return None
    candidates = [np.asarray(v['crop'][0][:2]) for v in views]
    if max(np.linalg.norm(a-b) for a in candidates for b in candidates) > 5*scale:
        return None
    x, y, w, h = crop
    if any(not (x+.05*w < p[0] < x+.95*w and y+.05*h < p[1] < y+.95*h)
           for p in candidates):
        return None
    # Keep an actual detector centroid, never the mean of several predictions.
    return next(np.asarray(v['crop'][0][:2]) for v in views if v['position'] == 1)


def repair_stale_triplets(points, track, case):
    """Repair only a three-observation plateau with a corroborated moving branch.

    Crop proposals must already exist. Their first observation must agree with
    the old path, and the next must move away consistently in all three temporal
    input positions. A remaining stale point is masked only when at least two
    views lack a candidate at its location. Missing points stay unobserved.
    """
    scale = track['width']/1920.
    views = {p['frame']: p['views'] for p in case['predictions']}
    bounded = {**track, 'break_frames': track.get('break_frames', []) +
               track.get('identity_break_frames', [])}
    spans = observation_spans(bounded, len(points))
    radius = max(1, round(.2*track['fps']))
    audit = []
    for f in sorted(views):
        if f+2 >= len(points) or any(points[j] is None for j in range(f, f+3)):
            continue
        anchor = points[f]
        if any(np.linalg.norm(points[j]-anchor) > 3*scale for j in (f+1, f+2)):
            continue
        # Every temporal inference must stay in the same established identity.
        span = next(((a, b) for a, b in spans if a <= f-2 and f+4 <= b), None)
        if span is None:
            continue
        a, b = span
        incoming = next((j for j in range(f-1, max(a, f-radius)-1, -1)
                         if points[j] is not None), None)
        outgoing = next((j for j in range(f+3, min(b, f+2+radius)+1)
                         if points[j] is not None), None)
        if (incoming is None or outgoing is None
                or np.linalg.norm(points[incoming]-anchor) < track['width']*.02
                or np.linalg.norm(points[outgoing]-points[f+2]) < track['width']*.01):
            continue
        # The anchor already exists in the accepted track; faint corroboration
        # is sufficient here. A newly admitted point still needs three >=.5 views.
        start = _stable_candidate(f, views[f], case['crop'], scale, minimum_score=.3)
        recovered = _stable_candidate(f+1, views.get(f+1, []), case['crop'], scale)
        if start is None or recovered is None or np.linalg.norm(start-anchor) > 5*scale:
            continue
        step = np.linalg.norm(recovered-anchor)
        if not (12*scale <= step <= track['width']*1.25/track['fps']):
            continue
        selected = {f+1: recovered.tolist()}
        tail = views.get(f+2, [])
        if (len(tail) == 3 and {v['position'] for v in tail} == {0, 1, 2}
                and all(v['window_start'] == f+2-v['position'] for v in tail)):
            missing = sum(not any(np.linalg.norm(np.asarray(c[:2])-points[f+2]) <= 5*scale
                                  for c in v['crop']) for v in tail)
            if missing >= 2:
                selected[f+2] = None
        previous = {j: points[j].tolist() for j in selected}
        for j, point in selected.items():
            points[j] = None if point is None else np.asarray(point)
        audit.append(dict(start_frame=f, end_frame=f+2, anchor_frame=f,
                          selected=selected, previous=previous, source='inferred',
                          reason='moving_crop_observation_stable_across_temporal_positions'))
    return audit
