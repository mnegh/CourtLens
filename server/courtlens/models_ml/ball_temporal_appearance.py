"""Offline temporal source-pixel and wrist context for observed locations.

The same image coordinate is inspected in nearby real frames. This is a
persistence cue, not an inferred ball path or a ball observation in those frames.
Missing frames and poses remain missing. No hard rejection rule is applied.
"""
import numpy as np

OFFSETS_S = (-.24, -.12, .12, .24)


def context_frames(times, frame, break_frames=()):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0) or not isinstance(frame, (int, np.integer))
            or not 0 <= frame < len(times)):
        raise ValueError('invalid observation clock or center frame')
    cuts = sorted(set([0, len(times)]+list(break_frames)))
    if any(not isinstance(c, (int, np.integer)) or not 0 <= c <= len(times) for c in cuts):
        raise ValueError('invalid camera cut')
    first = max(c for c in cuts if c <= frame)
    last = min(c for c in cuts if c > frame)-1
    result = []
    for offset in OFFSETS_S:
        target = times[frame]+offset
        index = int(np.searchsorted(times, target))
        candidates = [g for g in (index-1, index) if first <= g <= last and g != frame]
        chosen = min(candidates, key=lambda g: (abs(times[g]-target), g)) if candidates else None
        if chosen is not None and abs(times[chosen]-target) > .03+1e-8:
            chosen = None
        result.append(dict(requested_offset_s=offset, frame=chosen,
                           actual_offset_s=None if chosen is None else float(times[chosen]-times[frame])))
    return result


def wrist_context(xy, players, width):
    """Nearest usable detected wrist; absence is not evidence of no interaction."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)) or not np.isfinite(width) or width <= 0:
        raise ValueError('invalid coordinate or image width')
    wrists = []
    people = 0
    for person in players:
        try:
            box = np.asarray(person.get('box'), dtype=float)
            kps = np.asarray(person.get('kps'), dtype=float)
            confidence = float(person.get('conf', 0))
        except (TypeError, ValueError):
            continue
        if (box.shape != (4,) or not np.all(np.isfinite(box)) or box[2] <= box[0]
                or box[3] <= box[1] or not np.isfinite(confidence) or confidence < .7
                or kps.shape != (17, 3)):
            continue
        people += 1
        height = box[3]-box[1]
        for wrist in kps[9:11]:
            # Native pose peaks may exceed one; they are not probabilities.
            if np.all(np.isfinite(wrist)) and wrist[2] >= .5:
                distance = float(np.linalg.norm(xy-wrist[:2])/height)
                wrists.append((distance, height/width))
    nearest = min(wrists, default=None)
    return dict(pose_people=float(people), pose_wrists=float(len(wrists)),
                pose_wrist_proximity=np.nan if nearest is None else 1/(1+nearest[0]),
                pose_nearest_height_fraction=np.nan if nearest is None else nearest[1])


def temporal_appearance(center, neighbors):
    """Summarize four optional feature dictionaries at fixed time offsets.

    Each neighbor is a context_frames record plus `features` (or None).
    No missing pixel/pose value is replaced by a stationary observation.
    """
    if len(neighbors) != 4 or [n['requested_offset_s'] for n in neighbors] != list(OFFSETS_S):
        raise ValueError('expected four ordered context offsets')
    valid = [n for n in neighbors if n.get('features') is not None]
    for n in valid:
        dt = n.get('actual_offset_s')
        if dt is None or not np.isfinite(dt) or abs(dt-n['requested_offset_s']) > .03+1e-8:
            raise ValueError('context image time does not match its requested offset')
    output = dict(temporal_coverage=len(valid)/4,
        temporal_before_coverage=sum(n['actual_offset_s'] < 0 for n in valid)/2,
        temporal_after_coverage=sum(n['actual_offset_s'] > 0 for n in valid)/2)
    for r in (2, 4, 8, 16, 32):
        key = f'yellow_fraction_r{r}'
        fractions = [n['features'][key] for n in valid]
        color_changes = [np.mean([abs(n['features'][f'{c}_mean_r{r}']-center[f'{c}_mean_r{r}'])
                                 for c in ('blue', 'green', 'red')]) for n in valid]
        output[f'temporal_yellow_mean_r{r}'] = float(np.mean(fractions)) if valid else np.nan
        output[f'temporal_yellow_min_r{r}'] = float(min(fractions)) if valid else np.nan
        output[f'temporal_color_change_mean_r{r}'] = float(np.mean(color_changes)) if valid else np.nan
        output[f'temporal_color_change_max_r{r}'] = float(max(color_changes)) if valid else np.nan
        output[f'temporal_yellow_persistence_r{r}'] = (float(np.mean(np.minimum(fractions,center[key]))/center[key])
            if valid and center[key] > 0 else np.nan)
    for key in ('pose_wrist_proximity', 'pose_nearest_height_fraction'):
        values = [n['features'][key] for n in valid if np.isfinite(n['features'].get(key, np.nan))]
        output[f'pose_temporal_{key}_mean'] = float(np.mean(values)) if values else np.nan
        output[f'pose_temporal_{key}_spread'] = float(max(values)-min(values)) if values else np.nan
    return output
