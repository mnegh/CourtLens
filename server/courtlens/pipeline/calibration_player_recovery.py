"""Offline recovery of observed players discarded by an older camera mapping.

Reprojecting retained boxes cannot recover a player that was filtered out. This
helper admits fresh detector observations only along a continuous, unambiguous
track attached to an existing identity. It never interpolates boxes or poses.
"""
import copy

import numpy as np

from courtlens.court.calibrate import CourtMapper
from courtlens.pipeline.players import (
    COURT_MARGINS, MIN_HEIGHT_RATIO, _build_tracks, _filter_phantoms,
)


def _iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a, b]).all():
        return 0.
    intersection = np.maximum(0., np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
    area = float(np.prod(intersection))
    union = float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area)
    return area/union if union > 0 else 0.


def recover_calibration_players(artifact, detections, calibration, spec,
                                image_size, *, break_frames=()):
    """Return audited additions; callers explicitly build an isolated artifact.

    ``detections`` is a frame-keyed collection of full-frame person detections,
    optionally carrying actual pose outputs. The saved artifact must identify
    the old calibration used before its retained boxes were reprojected.
    Anchors require three same-frame, high-overlap matches to one saved identity.
    Missing observations must fail the old court bounds and pass the new bounds.
    No changes to existing observations, IDs, calibration or input collections.
    """
    metadata = artifact.get('calibration_reprojection', {})
    previous = metadata.get('source_calibration')
    if previous is None or spec.sport != 'padel':
        return []
    fps, stride = artifact.get('fps'), artifact.get('stride')
    if (fps is None or not np.isfinite(fps) or fps <= 0
            or isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0):
        return []
    width, height = image_size
    mapper, old_mapper = CourtMapper(calibration), CourtMapper(previous)
    mx, my = COURT_MARGINS['padel']
    saved = {int(f): ps for f, ps in artifact['frames'].items()}
    valid = {}
    for frame, persons in sorted(detections.items()):
        if not isinstance(frame, int) or frame < 0 or frame % stride:
            return []
        valid[frame] = []
        for person in persons:
            box = np.asarray(person.get('box', []), float)
            confidence = person.get('conf', 0.)
            if (box.shape != (4,) or not np.isfinite(box).all()
                    or confidence is None or not np.isfinite(confidence)
                    or not .7 <= confidence <= 1
                    or not (0 < box[0] < box[2] < width-1
                            and 0 < box[1] < box[3] < height-1)):
                continue
            feet = np.array([[(box[0]+box[2])/2, box[3]]])
            if not mapper.on_ground(feet)[0]:
                continue
            xy = mapper.to_court(feet)[0]
            expected = mapper.expected_pixel_height(xy)
            if (not np.isfinite(xy).all()
                    or not (0 < xy[0] < spec.width and 0 < xy[1] < spec.length)
                    or not expected or not np.isfinite(expected)
                    or box[3]-box[1] < MIN_HEIGHT_RATIO*expected):
                continue
            row = dict(box=box.tolist(), conf=float(confidence), feet_court=xy.tolist())
            if person.get('kps') is not None:
                kps = np.asarray(person['kps'], float)
                # Pose scores are heatmap peaks, unlike detector probabilities.
                if (kps.shape != (17, 3) or not np.isfinite(kps).all()
                        or np.any(kps[:, 2] < 0)):
                    continue
                row['kps'] = kps.tolist()
            old_xy = old_mapper.to_court(feet)[0]
            row['_old_outside'] = bool(old_mapper.on_ground(feet)[0]
                and np.isfinite(old_xy).all()
                and not (-mx <= old_xy[0] <= spec.width+mx
                         and -my <= old_xy[1] <= spec.length+my))
            row['_old_court'] = old_xy.tolist()
            valid[frame].append(row)
    filtered = _filter_phantoms(valid, spec.length/2, fps, stride)
    recovered = []
    for track in _build_tracks(filtered, stride):
        obs = track['obs']
        if len(obs) < 3 or (obs[-1][0]-obs[0][0])/fps < 1.5:
            continue
        if any(obs[0][0] < cut <= obs[-1][0] for cut in break_frames):
            continue
        if any(f1-f0 != stride or np.linalg.norm(np.asarray(x1)-x0) > 6*stride/fps
               for (f0, _, x0), (f1, _, x1) in zip(obs, obs[1:])):
            continue
        # A close encounter makes nearest-position track linking ambiguous.
        if any(np.linalg.norm(np.asarray(p['feet_court'])-xy) < .5
               for f, i, xy in obs for p in valid[f]
               if p is not filtered[f][i]):
            continue
        anchors, conflicts = [], False
        for frame, i, _ in obs:
            person = filtered[frame][i]
            matches = [p for p in saved.get(frame, [])
                       if _iou(person['box'], p.get('box', [])) >= .6]
            if len(matches) > 1:
                conflicts = True
                break
            if matches and matches[0].get('pid'):
                anchors.append((frame, matches[0]['pid']))
        if (conflicts or len(anchors) < 3 or len({pid for _, pid in anchors}) != 1
                or (anchors[-1][0]-anchors[0][0])/fps < .24-1e-8):
            continue
        pid = anchors[0][1]
        additions = []
        for frame, i, _ in obs:
            person = filtered[frame][i]
            existing = saved.get(frame, [])
            if any(_iou(person['box'], p.get('box', [])) >= .3 for p in existing):
                continue
            if any(p.get('pid') == pid for p in existing):
                conflicts = True
                break
            if (not person['_old_outside']
                    or min(abs(frame-f) for f, _ in anchors)/fps > 6):
                continue
            side = person['feet_court'][1] < spec.length/2
            if (len(existing) >= 4 or sum((p['feet_court'][1] < spec.length/2) == side
                                         for p in existing) >= 2):
                continue
            observed = {k: copy.deepcopy(v) for k, v in person.items() if not k.startswith('_')}
            observed['pid'] = pid
            additions.append(dict(frame=frame, player=observed,
                old_camera_feet_court=person['_old_court'],
                anchor_frames=[f for f, _ in anchors],
                observed_track_frames=[f for f, _, _ in obs],
                reason='observed_identity_track_rejected_by_old_camera_bounds'))
        if not conflicts:
            recovered.extend(additions)
    # Independent branches must never install the same identity twice.
    keys = [(r['frame'], r['player']['pid']) for r in recovered]
    return recovered if len(keys) == len(set(keys)) else []
