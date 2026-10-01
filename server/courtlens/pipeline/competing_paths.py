"""Observed competing ball paths around a one-frame tracking switch.

Experimental: caller must explicitly apply this before interpolation/smoothing.
"""
import numpy as np


def split_competing_paths(points, segments, candidates, width, fps, *, pframes=None, stride=3):
    """Recover a strong parallel path without fitting a flight between objects.

    Three simultaneous, separated observations establish a competing identity.
    The selected replacement consists entirely of unique detector candidates;
    the local quadratic checks continuity, never supplies missing positions.
    Mutates points only for accepted proposals, returning new spans and audit.
    """
    scale = width/1920.
    radius = max(3, round(.12*fps))
    result, audit = [], []
    for first, last in segments:
        start = first
        for gap in range(first+radius, last-radius+1):
            if points[gap] is not None or gap-radius < start:
                continue
            before = list(range(gap-radius, gap))
            after = list(range(gap+1, gap+radius+1))
            if not all(points[g] is not None for g in before+after):
                continue
            # Existing outgoing observations must themselves have strong raw
            # support; a filled or weak outgoing branch cannot select identity.
            if not all(any(c[2] >= .8 and np.linalg.norm(np.asarray(c[:2])-points[g]) < .01
                           for c in candidates[g]) for g in after):
                continue
            selected = {}
            next_point = np.asarray(points[after[0]])
            for g in range(gap, gap-radius-1, -1):
                eligible = [c for c in candidates[g] if c[2] >= .8
                            and np.linalg.norm(np.asarray(c[:2])-next_point) <= 30*scale]
                if len(eligible) != 1:
                    break
                selected[g] = np.asarray(eligible[0][:2])
                next_point = selected[g]
            if len(selected) != radius+1:
                continue
            distances = [float(np.linalg.norm(selected[g]-points[g])) for g in before]
            if min(distances) < 35*scale:
                continue
            frames = before+[gap]+after
            xy = np.asarray([selected[g] if g in selected else points[g] for g in frames])
            ts = (np.asarray(frames)-gap)/fps
            design = np.column_stack([np.ones(len(ts)), ts, ts*ts])
            errors = np.linalg.norm(xy-design@np.linalg.lstsq(design, xy, rcond=None)[0], axis=1)
            rms = float(np.sqrt(np.mean(errors**2)))
            if rms > 2*scale or errors.max() > 4*scale or np.linalg.norm(np.ptp(xy, axis=0)) < 12*scale:
                continue
            boundary = before[0]
            if boundary-start < 3:
                continue
            row = dict(frame=gap, boundary_frame=boundary, action='applied',
                reason='simultaneous_separated_raw_paths', source='inferred',
                observed_support_frames=frames, replacement_frames=sorted(selected),
                previous_points=[None if points[g] is None else np.asarray(points[g]).tolist()
                                 for g in sorted(selected)],
                selected_points=[selected[g].tolist() for g in sorted(selected)],
                competing_distances_px=distances, rms_px=rms,
                max_error_px=float(errors.max()))
            # A smooth yellow racket can beat the real ball's detector score.
            # Include unassigned poses: missing player IDs are not evidence
            # that the racket is absent. This is an abstention, not a claim
            # that every wrist-adjacent candidate is necessarily a racket.
            if pframes:
                from courtlens.pipeline.contact_context import racket_distance
                distances, pose_frames, close_poses = [], set(), set()
                for g, point in zip(frames, xy):
                    nearby = [j for j in range(max(first,g-stride), min(last,g+stride)+1)
                              if pframes.get(j)]
                    if not nearby:
                        break
                    pose = min(nearby, key=lambda j:(abs(j-g),j))
                    values = [racket_distance(point, player) for player in pframes[pose]
                              if player.get('conf',0) >= .7]
                    values = [d for d in values if d is not None]
                    if not values:
                        break
                    distances.append(min(values)); pose_frames.add(pose)
                    if min(values) <= .35:
                        close_poses.add(pose)
                row['nearest_wrist_distances'] = distances
                row['pose_frames'] = sorted(pose_frames)
                if (len(distances) == len(frames) and len(close_poses) >= 2
                        and sum(d <= .35 for d in distances) > len(frames)/2):
                    row.update(action='retained', reason='new_path_remains_at_visible_wrists')
                    audit.append(row)
                    continue
            audit.append(row)
            result.append([start, boundary-1]); start = boundary
            for g, point in selected.items():
                points[g] = point
        result.append([start, last])
    return result, audit
