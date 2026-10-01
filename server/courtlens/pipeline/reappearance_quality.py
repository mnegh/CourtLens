"""Experimental uncertainty mask for disputed ball returns at a shoulder."""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans


def mask_disputed_reappearances(points, track, case, pframes, stride=3):
    """Mask, never replace, a body-overlap point disputed by temporal views.

    Three stable crop predictions must disagree with the old centroid, which
    may be corroborated by at most one full-frame temporal view. Both competing
    centers must overlap the same confident shoulder after a short dropout.
    """
    scale = track['width']/1920.
    bounded = {**track, 'break_frames': track.get('break_frames', []) +
               track.get('identity_break_frames', [])}
    spans = observation_spans(bounded, len(points))
    audit = []
    for row in case['predictions']:
        f = row['frame']
        if f < 2 or f >= len(points) or points[f] is None:
            continue
        span = next(((a, b) for a, b in spans if a <= f-2 and f+2 <= b), None)
        if span is None or any(points[j] is not None for j in (f-1, f-2)):
            continue
        a, _ = span
        preceding = next((j for j in range(f-3, max(a, f-round(.32*track['fps']))-1, -1)
                          if points[j] is not None), None)
        if preceding is None:
            continue
        candidate = _stable_candidate(f, row['views'], case['crop'], scale)
        if candidate is None:
            continue
        old = points[f]
        separation = float(np.linalg.norm(candidate-old))
        if separation <= 8*scale:
            continue
        full_support = sum(any(np.linalg.norm(np.asarray(c[:2])-old) <= 5*scale
                               for c in view['full']) for view in row['views'])
        if full_support > 1:
            continue
        overlaps = []
        for player in nearby_players(pframes, f, stride):
            if player.get('conf', 0) < .7 or not player.get('pid'):
                continue
            height = player['box'][3]-player['box'][1]
            if height <= 0 or separation > .15*height:
                continue
            for index in (5, 6):
                shoulder = player['kps'][index]
                if (shoulder[2] >= .8
                        and max(np.linalg.norm(old-shoulder[:2]),
                                np.linalg.norm(candidate-shoulder[:2])) <= .08*height):
                    overlaps.append((player['pid'], index))
        if len({pid for pid, _ in overlaps}) != 1:
            continue
        points[f] = None
        audit.append(dict(frame=f, previous_point=old.tolist(), competing_crop_point=candidate.tolist(),
            preceding_observation=preceding, full_view_support=full_support,
            separation_px=separation, player_id=overlaps[0][0], source='inferred',
            reason='disputed_shoulder_overlap_after_dropout'))
    return audit


def recover_disputed_reappearances(points, track, audit, pframes, stride=3):
    """Admit a crop observation only when a separate outgoing fit supports it.

    The fit predicts where to look; the returned point is the measured crop
    centroid. Failure leaves the disputed point masked.
    """
    scale = track['width']/1920.
    bounded = {**track, 'break_frames': track.get('break_frames', []) +
               track.get('identity_break_frames', [])}
    spans = observation_spans(bounded, len(points))
    for row in audit:
        f = row['frame']; row['action'] = 'masked'
        if not any(a <= f and f+4 <= b for a, b in spans):
            continue
        frames = list(range(f+1, f+5))
        if any(points[j] is None for j in frames):
            continue
        xy = np.asarray([points[j] for j in frames]); ts=(np.asarray(frames)-f)/track['fps']
        design=np.column_stack([np.ones(4), ts, ts*ts])
        coef=np.linalg.lstsq(design, xy, rcond=None)[0]
        errors=np.linalg.norm(design@coef-xy, axis=1)
        candidate=np.asarray(row['competing_crop_point'])
        old_error=float(np.linalg.norm(coef[0]-row['previous_point']))
        crop_error=float(np.linalg.norm(coef[0]-candidate))
        if (np.sqrt(np.mean(errors**2)) > 1.5*scale or errors.max() > 3*scale
                or old_error < 8*scale or crop_error > 4*scale
                or np.linalg.norm(coef[1]) < track['width']*.1):
            continue
        from courtlens.pipeline.contact_context import racket_distance
        departed=[]
        for j in frames:
            player=next((p for p in nearby_players(pframes,j,stride)
                         if p.get('pid')==row['player_id'] and p.get('conf',0)>=.7),None)
            distance=racket_distance(points[j],player) if player is not None else None
            if distance is not None and distance >= .35:
                departed.append(j)
        if len(departed) < 2:
            continue
        points[f]=candidate
        row.update(action='recovered', outgoing_frames=frames, departure_frames=departed,
                   old_prediction_error_px=old_error, crop_prediction_error_px=crop_error,
                   outgoing_fit_rms_px=float(np.sqrt(np.mean(errors**2))))
