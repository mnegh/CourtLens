"""Experimental recovery of interior flight observations from crop detections.

A robust image arc schedules detector checks; its projected points never become
measurements. Neither the proposal nor the recovery consumes reference labels,
camera calibration or estimated speed. Smoothness does not establish ball
identity, live play or physical accuracy.
"""
import numpy as np

from courtlens.pipeline.launch_crop_recovery import launch_crop
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans, track_observations


def _spans(track, count):
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    return observation_spans(bounded, count)


def propose_flight_observations(track, selection):
    """Flag interior outliers supported by a continuous observed image arc.

    Use actual time and a cubic image curve to allow perspective curvature.
    Eight iterations of joint XY Huber weighting reduce isolated centroid
    contamination. At least ten close observations must support the curve.
    Keep three observations on each side and leave the launch prefix alone.
    These thresholds are development heuristics, not calibrated uncertainty.
    """
    if selection['reason'] or not track.get('points_raw') or 'segments' not in track:
        return None
    times, pixels, observed = track_observations(track)
    frames = np.asarray(selection['frames'])
    hit = selection['hit_frame']
    if (frames.ndim != 1 or frames.dtype.kind not in 'iu' or len(frames) < 12
            or not 0 <= hit < len(times) or frames[0] <= hit
            or frames[-1] >= len(times) or np.any(np.diff(frames) != 1)):
        return None
    if (abs(selection['contact_time_s']-times[hit]) > 1e-8
            or np.ptp(times[frames]) < .4-1e-8
            or not observed[hit:frames[-1]+1].all()
            or not any(a <= hit and frames[-1] <= b for a, b in _spans(track, len(times)))):
        return None
    scale = track['width']/1920.
    if not np.isfinite(scale) or scale <= 0:
        return None
    time = (times[frames]-times[frames[0]])/np.ptp(times[frames])
    design = np.column_stack([np.ones(len(frames)), time, time*time, time**3])
    weights = np.ones(len(frames))
    for _ in range(8):
        root = np.sqrt(weights[:, None])
        coefficients = np.linalg.lstsq(design*root, pixels[frames]*root, rcond=None)[0]
        expected = design@coefficients
        errors = np.linalg.norm(expected-pixels[frames], axis=1)
        weights = np.minimum(1., 2*scale/np.maximum(errors, 1e-8))
    inliers = errors <= 4*scale
    if inliers.sum() < 10 or np.sqrt(np.mean(errors[inliers]**2)) > 2*scale:
        return None
    candidates = [dict(frame=int(f), error_px=float(errors[i]), expected_xy=expected[i].tolist())
                  for i, f in enumerate(frames)
                  if 3 <= i < len(frames)-3 and times[f]-times[hit] >= .16-1e-8
                  and errors[i] >= 6*scale]
    if not candidates:
        return None
    return dict(hit_frame=int(hit), candidates=candidates, frames=frames.tolist(),
                errors_px=errors.tolist(), inlier_frames=frames[inliers].tolist())


def recover_flight_observations(track, selection, case):
    """Return an audit of actual crop centroids, without mutating any input.

    Require the fixed contact-centred crop, three confident agreeing temporal
    positions, and a middle-view centroid within three scaled pixels of the
    image arc that at least halves the old error. Correlated detector agreement
    cannot substitute for source review or downstream evaluation.
    """
    proposal = propose_flight_observations(track, selection)
    if (proposal is None or case.get('gap_frame') != selection['hit_frame']
            or case.get('crop') != launch_crop(track, selection['hit_frame'])):
        return None
    predictions = case.get('predictions', [])
    by_frame = {r['frame']: r['views'] for r in predictions}
    if len(by_frame) != len(predictions):
        return None
    times, pixels, _ = track_observations(track)
    spans = _spans(track, len(times))
    scale = track['width']/1920.
    recovered, rejected = [], []
    for suspect in proposal['candidates']:
        frame = suspect['frame']
        views = by_frame.get(frame, [])
        reason = None
        if not any(a <= frame-2 and frame+2 <= b for a, b in spans):
            reason = 'temporal_boundary'
        elif (len(views) != 3 or any(not v.get('crop') or len(v['crop'][0]) != 3
                                   or not np.isfinite(v['crop'][0]).all()
                                   or not .5 <= v['crop'][0][2] <= 1 for v in views)):
            reason = 'insufficient_confident_views'
        candidate = None if reason else _stable_candidate(frame, views, case['crop'], scale)
        if candidate is None:
            rejected.append(dict(frame=frame, reason=reason or 'inconsistent_views'))
            continue
        error = float(np.linalg.norm(candidate-np.asarray(suspect['expected_xy'])))
        if error > 3*scale or error > .5*suspect['error_px']:
            rejected.append(dict(frame=frame, reason='insufficient_arc_agreement',
                                 candidate_error_px=error))
            continue
        middle = next(v for v in views if v['position'] == 1)
        recovered.append(dict(frame=frame, previous_xy=pixels[frame].tolist(),
            xy=candidate.tolist(), original_error_px=suspect['error_px'],
            candidate_error_px=error, confidence=float(middle['crop'][0][2])))
    return dict(proposal=proposal, recovered=recovered, rejected=rejected)
