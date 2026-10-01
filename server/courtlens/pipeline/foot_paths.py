"""Offline recovery of observed ball paths competing with an ankle-following track."""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance


def _pose_at(pframes, frame, stride, first, last):
    nearby = [f for f in range(max(first, frame-stride), min(last, frame+stride)+1)
              if pframes.get(f)]
    return min(nearby, key=lambda f: (abs(f-frame), f)) if nearby else None


def _foot_support(points, frames, pframes, stride, first, last):
    rows = []
    for f in frames:
        if points[f] is None:
            return None
        pose = _pose_at(pframes, f, stride, first, last)
        if pose is None:
            return None
        choices = []
        for player in pframes[pose]:
            height = player['box'][3]-player['box'][1]
            if player.get('conf', 0) < .5 or height <= 0 or not player.get('pid'):
                continue
            for side, ankle in enumerate(player.get('kps', [])[15:17]):
                if ankle[2] < .8:
                    continue
                offset = (np.asarray(points[f])-ankle[:2])/height
                choices.append((float(np.linalg.norm(offset)), player['pid'], side,
                                offset, player))
        if not choices:
            return None
        best = min(choices, key=lambda item: item[0])
        if best[0] > .16:
            return None
        rows.append(dict(frame=f, pose_frame=pose, distance=best[0], pid=best[1],
                         ankle=best[2], offset=best[3], player=best[4]))
    if (len({(r['pid'], r['ankle']) for r in rows}) != 1
            or len({r['pose_frame'] for r in rows}) < 2):
        return None
    # A briefly nearby floor bounce is not a shoe: require the selected path
    # to stay in a small region relative to the same moving ankle.
    offsets = np.asarray([r['offset'] for r in rows])
    if np.linalg.norm(np.ptp(offsets, axis=0)) > .16:
        return None
    return rows


def recover_foot_paths(points, segments, candidates, width, fps, pframes, *, stride=3):
    """Replace a competing path with real candidates and start a new identity span.

    Requires ankle-relative persistence, a strong smooth outgoing branch near
    that player's wrist, and subsequent departure. Optional backward support
    consists only of unique raw candidates; fits never supply ball positions.
    ``points`` must contain only accepted detections and is mutated in place.
    """
    scale = width/1920.
    before_count, after_count = max(3, round(.12*fps)), max(5, round(.2*fps))
    back_count = max(1, round(.08*fps))
    result, audit = [], []
    for first, last in segments:
        start, occupied_until = first, first-1
        for frame in range(first+before_count, last-after_count+2):
            if frame <= occupied_until or points[frame] is None:
                continue
            rows = candidates[frame:frame+after_count]
            if (any(not row or row[0][2] < .8 for row in rows)
                    or np.linalg.norm(np.asarray(rows[0][0][:2])-points[frame]) < 25*scale):
                continue
            before = list(range(frame-before_count, frame))
            feet = _foot_support(points, before, pframes, stride, start, last)
            if feet is None:
                continue
            xy = np.asarray([row[0][:2] for row in rows])
            separated = sum(points[f] is not None and
                np.linalg.norm(xy[i]-points[f]) >= 25*scale
                for i, f in enumerate(range(frame, frame+after_count)))
            if separated < before_count:
                continue
            times = np.arange(after_count)/fps
            design = np.column_stack([np.ones(after_count), times, times*times])
            coef = np.linalg.lstsq(design, xy, rcond=None)[0]
            errors = np.linalg.norm(design@coef-xy, axis=1)
            if (np.sqrt(np.mean(errors**2)) > 2*scale or errors.max() > 4*scale
                    or np.linalg.norm(xy[-1]-xy[0]) < 20*scale):
                continue
            pid = feet[-1]['pid']
            wrist = []
            for f, point in [(frame, xy[0]), (frame+after_count-1, xy[-1])]:
                pose = _pose_at(pframes, f, stride, start, last)
                players = [p for p in pframes.get(pose, [])
                           if p.get('pid') == pid and p.get('conf', 0) >= .5]
                if len(players) != 1:
                    break
                distance = racket_distance(point, players[0])
                if distance is None:
                    break
                wrist.append(distance)
            if len(wrist) != 2 or wrist[0] > .4 or wrist[1] < .5 or wrist[1] < wrist[0]+.25:
                continue
            selected = {frame+i: point for i, point in enumerate(xy)}
            backward = []
            for f in range(frame-1, max(start+2, frame-back_count)-1, -1):
                t = (f-frame)/fps
                prediction = np.asarray([1, t, t*t])@coef
                eligible = [c for c in candidates[f] if c[2] >= .3
                            and np.linalg.norm(np.asarray(c[:2])-prediction) <= 8*scale]
                if len(eligible) != 1:
                    break
                selected[f] = np.asarray(eligible[0][:2]); backward.append(f)
            boundary = min(selected)
            if boundary-start < 3:
                continue
            audit.append(dict(frame=frame, boundary_frame=boundary, player_id=pid,
                reason='ankle_relative_path_and_observed_wrist_departure', source='inferred',
                ankle_support_frames=before,
                ankle_pose_frames=[r['pose_frame'] for r in feet],
                ankle_distances=[r['distance'] for r in feet],
                ankle_offsets=[r['offset'].tolist() for r in feet],
                wrist_distances=wrist, strong_support_frames=list(selected)[:after_count],
                backward_support_frames=sorted(backward), replacement_frames=sorted(selected),
                previous_points=[None if points[f] is None else np.asarray(points[f]).tolist()
                                 for f in sorted(selected)],
                selected_points=[selected[f].tolist() for f in sorted(selected)],
                fit_rms_px=float(np.sqrt(np.mean(errors**2)))))
            result.append([start, boundary-1]); start = boundary
            for f, point in selected.items():
                points[f] = point
            occupied_until = max(selected)
        result.append([start, last])
    return result, audit
