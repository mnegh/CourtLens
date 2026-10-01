"""Offline recovery of suspect launch observations from corroborated crop detections.

Only the prefix independently flagged by image/racket evidence is eligible.
Crop observations remain model predictions; temporal agreement is correlated
evidence, not proof of ball identity, live play, or numerical speed accuracy.
"""
import numpy as np

from courtlens.pipeline.departure_observations import propose_departure_observations
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans, track_observations


def launch_crop(track, hit_frame):
    """A fixed relative-size crop around the existing contact observation."""
    _, pixels, observed = track_observations(track)
    if not 0 <= hit_frame < len(observed) or not observed[hit_frame]:
        return None
    width, height = track['width'], track['height']
    w, h = round(width/3), round(height/3)
    if w <= 0 or h <= 0:
        return None
    cx, cy = pixels[hit_frame]
    return [max(0, min(width-w, round(cx-w/2))),
            max(0, min(height-h, round(cy-h/2))), w, h]


def recover_launch_observations(track, selection, event, pframes, stride, case):
    """Return an isolated corrected track/window, or None without a recovery.

    Case contains detector outputs from the automatic contact-centered crop.
    Each restored point needs three agreeing default-threshold temporal views,
    a confident interior centroid, and substantially better agreement with the
    observed outgoing image arc. Use the actual middle-view measurement.
    Unrecovered prefix points stay excluded. Never alter contact time, the
    original track, the outgoing tail, or any event/annotation.
    """
    if not track.get('points_raw'):
        return None
    proposal = propose_departure_observations(track, selection, event, pframes, stride)
    if (proposal is None or case.get('gap_frame') != selection['hit_frame']
            or case.get('crop') != launch_crop(track, selection['hit_frame'])):
        return None
    predictions = case.get('predictions', [])
    by_frame = {r['frame']: r['views'] for r in predictions}
    if len(by_frame) != len(predictions):
        return None
    times, pixels, _ = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    hit = selection['hit_frame']
    tail = proposal['frames']
    time = times[tail]-times[hit]
    design = np.column_stack([np.ones(len(tail)), time, time*time])
    coefficients = np.linalg.lstsq(design, pixels[tail], rcond=None)[0]
    scale = track['width']/1920.
    recovered, rejected = [], []
    for frame, original_error in zip(proposal['omitted_frames'], proposal['prefix_errors_px']):
        views = by_frame.get(frame, [])
        reason = None
        if not any(a <= frame-2 and frame+2 <= b for a, b in spans):
            reason = 'temporal_context_crosses_boundary'
        elif (len(views) != 3 or any(not v.get('crop') or len(v['crop'][0]) != 3
                                   or not np.isfinite(v['crop'][0]).all()
                                   or not .5 <= v['crop'][0][2] <= 1 for v in views)):
            reason = 'insufficient_confident_temporal_views'
        candidate = None if reason else _stable_candidate(frame, views, case['crop'], scale)
        if candidate is None:
            rejected.append(dict(frame=frame, reason=reason or 'inconsistent_temporal_views'))
            continue
        t = times[frame]-times[hit]
        expected = np.array([1., t, t*t])@coefficients
        error = float(np.linalg.norm(candidate-expected))
        if error > 12.*scale or error > .5*original_error:
            rejected.append(dict(frame=frame, reason='insufficient_image_arc_agreement',
                                 candidate_error_px=error, original_error_px=original_error))
            continue
        middle = next(v for v in views if v['position'] == 1)
        recovered.append(dict(frame=frame, xy=candidate.tolist(),
            previous_xy=pixels[frame].tolist(), original_error_px=original_error,
            candidate_error_px=error, confidence=float(middle['crop'][0][2]),
            temporal_views=[dict(window_start=v['window_start'], position=v['position'],
                                 candidate=v['crop'][0]) for v in views]))
    if not recovered:
        return None
    # Copy only the replaced measurement array. Everything else is read-only.
    corrected = {**track, 'points_raw': list(track['points_raw'])}
    for row in recovered:
        corrected['points_raw'][row['frame']] = row['xy'][:]
    frames = sorted([r['frame'] for r in recovered]+tail)
    selected = {**selection, 'frames': frames, 'duration_s': float(np.ptp(times[frames]))}
    return dict(track=corrected, selection=selected, audit=dict(
        departure_proposal=proposal, crop=case['crop'], recovered=recovered,
        unrecovered=rejected, evidence='observed_crop_centroid_in_three_temporal_positions'))
