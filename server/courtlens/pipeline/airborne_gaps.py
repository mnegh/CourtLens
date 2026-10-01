"""Experimental recovery of an airborne path across a dropout into footwear."""
import numpy as np

from courtlens.pipeline.foot_paths import _foot_support


def recover_airborne_gaps(points, segments, candidates, pframes, width, fps, stride=3):
    """Use incoming observations to choose a unique returning candidate branch.

    Require persistent ankle-relative evidence for the selected wrong branch,
    six strong incoming observations and a short, low-residual quadratic fit.
    Predictions only gate real candidates: they never become observations.
    Commit only after three returning observations reconnect to the old path.
    All searches stay within the existing identity/cut segment.
    """
    scale = width/1920.
    incoming_count = max(6, round(.24*fps))
    foot_count = max(3, round(.12*fps))
    horizon = max(1, round(.56*fps))
    audit = []
    occupied = -1
    for first, last in segments:
        for start in range(first+incoming_count, last-foot_count+1):
            if start <= occupied or points[start] is not None or points[start-1] is None:
                continue
            incoming = list(range(start-incoming_count, start))
            if any(points[f] is None or not any(c[2] >= .7 and
                    np.linalg.norm(np.asarray(c[:2])-points[f]) < 1e-5
                    for c in candidates[f]) for f in incoming):
                continue
            foot_start = start
            while foot_start <= min(last, start+round(.32*fps)) and points[foot_start] is None:
                foot_start += 1
            if foot_start+foot_count-1 > last or foot_start-start > round(.32*fps):
                continue
            feet = _foot_support(points, range(foot_start, foot_start+foot_count),
                                 pframes, stride, first, last)
            if feet is None:
                continue
            times = (np.asarray(incoming)-(start-1))/fps
            design = np.column_stack([np.ones(len(times)), times, times*times])
            xy = np.asarray([points[f] for f in incoming])
            coef = np.linalg.lstsq(design, xy, rcond=None)[0]
            errors = np.linalg.norm(design@coef-xy, axis=1)
            if np.sqrt(np.mean(errors**2)) > 2*scale or errors.max() > 4*scale:
                continue
            def predict(f):
                t = (f-(start-1))/fps
                return np.asarray([1, t, t*t])@coef
            # A low ball near a foot is insufficient: the incoming branch must
            # predict a separate object well above the same player's ankle.
            if any(predict(r['frame'])[1] > points[r['frame']][1]-.6*
                   (r['player']['box'][3]-r['player']['box'][1]) for r in feet):
                continue
            selected = {}; observed = []; strong = []; end = None
            for f in range(start, min(last, start+horizon-1)+1):
                prediction = predict(f)
                eligible = [c for c in candidates[f] if c[2] >= .3 and
                            np.linalg.norm(np.asarray(c[:2])-prediction) <= 12*scale]
                if len(eligible) > 1:
                    # No candidate-order tie breaking across distinct objects.
                    break
                if not eligible:
                    selected[f] = None
                    continue
                c = eligible[0]
                if observed:
                    previous_frame = observed[-1]
                    expected_step = prediction-predict(previous_frame)
                    actual_step = np.asarray(c[:2])-selected[previous_frame]
                    if (np.linalg.norm(expected_step) >= 3*scale
                            and np.dot(actual_step, expected_step) <= 0):
                        selected[f] = None
                        continue
                selected[f] = list(c[:2]); observed.append(f)
                if c[2] >= .7: strong.append(f)
                if (len(observed) >= 3 and len(strong) >= 2
                        and points[f] is not None
                        and np.linalg.norm(points[f]-c[:2]) <= 5*scale):
                    end = f
                    break
            if end is None or end < foot_start+foot_count-1:
                continue
            previous = {f: None if points[f] is None else points[f].tolist() for f in selected}
            for f, point in selected.items():
                points[f] = None if point is None else np.asarray(point)
            occupied = end
            audit.append(dict(start_frame=start, end_frame=end,
                incoming_frames=incoming, ankle_frames=[r['frame'] for r in feet],
                player_id=feet[0]['pid'], observed_frames=observed,
                strong_return_frames=strong, selected=selected, previous=previous,
                fit_rms_px=float(np.sqrt(np.mean(errors**2))), source='inferred',
                reason='incoming_airborne_path_across_ankle_dropout'))
    return audit
