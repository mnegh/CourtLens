"""Experimental racket contacts at adjacent tracker segment boundaries.

Abrupt racket reversals can split a continuous observed path. Share a local
classifier window only when both flight branches meet at a visible wrist.
Tracking segments and observations remain untouched; explicit cuts stay hard.
"""
import numpy as np

from courtlens.models_ml.event_features import REF_FPS, WINDOW, window_features
from courtlens.pipeline.racket_wall_conflicts import racket_support
from courtlens.pipeline.trajectory import observation_spans, track_observations


def recover_boundary_hits(events, track, pframes, stride, classifier, *, service_geometry=None):
    """Return inferred hits and their evidence for ordinary context filtering.

This does not decide whether the contact belongs to a live rally. Existing
contacts take precedence, including unscored and manual contacts. A contact
at a branch's outer endpoint may delimit that flight; interior contacts veto it.
"""
    if not track.get('points_raw') or not track.get('segments') or classifier is None:
        return [], []
    times, pixels, observed = track_observations(track)
    spans = observation_spans(track, len(times))
    width = track['width']
    if not np.isfinite(width) or width <= 0:
        return [], []
    fps = track['fps']
    step = max(1, round(fps/REF_FPS))
    radius = max(5, round(.16*fps))
    pad = max(WINDOW*step, radius)
    cuts = list(track.get('break_frames', [])) + list(track.get('identity_break_frames', []))
    eligible = []
    for (a, b), (c, d) in zip(spans, spans[1:]):
        if c != b+1:
            continue
        for h in (b, c):
            first, last = h-pad, h+pad
            if (first < a or last > d
                    or any(first < cut <= last for cut in cuts)
                    or not observed[first:last+1].all()
                    or any(abs(e['frame']-h) <= 3 for e in events)):
                continue
            # The existing classifier samples by frame stride. Do not feed it
            # an irregular clock while pretending it represents CFR features.
            if not np.allclose(np.diff(times[first:last+1]), 1/fps, rtol=1e-5, atol=1e-8):
                continue
            feature = window_features(track['points_raw'], h, width, step=step)
            if feature is not None:
                eligible.append((h, a, b, c, d, feature))
    if not eligible:
        return [], []
    probabilities = np.asarray(classifier.booster.predict(
        np.asarray([v[-1] for v in eligible]), num_threads=4))
    if probabilities.ndim != 2 or probabilities.shape[0] != len(eligible) or probabilities.shape[1] < 3:
        raise ValueError('event classifier must return per-class probabilities')
    supported = []
    for (h, a, b, c, d, _), probs in zip(eligible, probabilities):
        if (not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1)
                or not np.isclose(probs.sum(), 1) or probs[1] < .6):
            continue
        hit = dict(frame=h, type='hit', confidence=float(probs[1]))
        support = racket_support({**track, 'segments': [[a, d]]}, hit, pframes, stride,
                                 service_geometry=service_geometry)
        if support is None:
            continue
        first, last = support['fits'][0]['frames'][0], support['fits'][1]['frames'][-1]
        if any(first < e['frame'] < last for e in events):
            continue
        supported.append((hit, dict(frame=h, confidence=hit['confidence'],
            probabilities=probs.tolist(), original_segments=[[a, b], [c, d]],
            evidence=support, source='inferred',
            reason='adjacent_observed_branches_meet_at_racket')))
    recovered, audit = [], []
    for hit, evidence in sorted(supported, key=lambda row: (-row[0]['confidence'], row[0]['frame'])):
        if any(abs(e['frame']-hit['frame']) <= 3 for e in recovered):
            continue
        recovered.append(hit)
        audit.append(evidence)
    return sorted(recovered, key=lambda e: e['frame']), sorted(audit, key=lambda e: e['frame'])
