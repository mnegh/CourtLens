"""Conservative temporal-edit detection from player jumps and source pixels.

The camera can stay fixed while an editor removes time. Court/background change
alone misses those cuts. Player identities are deliberately ignored: detections
are assigned by geometry, then a source-image discontinuity must confirm a jump.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _boxes(players):
    return np.asarray([p['box'] for p in players if p.get('conf', 0) >= .7
                       and p['box'][3] > p['box'][1] and p['box'][2] > p['box'][0]],
                      dtype=float).reshape(-1, 4)


def _distances(before, after):
    centers_a = (before[:, :2]+before[:, 2:])/2
    centers_b = (after[:, :2]+after[:, 2:])/2
    heights_a = before[:, 3]-before[:, 1]
    heights_b = after[:, 3]-after[:, 1]
    costs = np.linalg.norm(centers_a[:, None]-centers_b[None], axis=2)
    costs /= (heights_a[:, None]+heights_b[None])/2
    i, j = linear_sum_assignment(costs)
    return costs[i, j]


def pose_cut_proposals(players, fps):
    """Bracket edits with stable poses surrounding simultaneous player jumps.

Missing/extra people or long gaps are insufficient evidence. Proposals are not
cut markers until source pixels locate a unique strong discontinuity.
"""
    stride = int(players.get('stride', 3))
    if not np.isfinite(fps) or fps <= 0 or stride <= 0 or stride/fps > .16:
        return []
    frames = sorted((int(f), _boxes(ps)) for f, ps in players.get('frames', {}).items())
    proposals = []
    for idx in range(1, len(frames)-2):
        (pf, pb), (a, ab), (b, bb), (nf, nb) = frames[idx-1:idx+3]
        if not all(3 <= len(boxes) <= 4 for boxes in [pb, ab, bb, nb]):
            continue
        if any(y-x > stride for x, y in [(pf, a), (a, b), (b, nf)]):
            continue
        distances = _distances(ab, bb)
        before = float(np.median(_distances(pb, ab)))
        after = float(np.median(_distances(bb, nb)))
        if max(before, after) > .25:
            continue
        large_jump = sum(distances > 1.) >= 2
        # Some edits keep roughly the same formation. Require a broader
        # simultaneous jump and a large change relative to ordinary movement,
        # rather than lowering the existing two-player threshold globally.
        relative_jump = float(np.median(distances)/max(.05,before,after))
        relative_group_jump = (sum(distances > .35) >= 3
                               and np.median(distances) >= .45
                               and relative_jump >= 6.)
        if not large_jump and not relative_group_jump:
            continue
        proposals.append(dict(first=a, last=b, distances=distances.tolist(),
                              proposal_kind='large_jump' if large_jump else 'relative_group_jump',
                              relative_jump=relative_jump,
                              background_pose_motion=max(before,after),
                              boxes_before=ab.tolist(), boxes_after=bb.tolist()))
    return proposals


def refine_cut_frames(frames, first_frame, proposal, width, height):
    """Score adjacent decoded frames, removing uniform brightness changes.

Require an isolated pixel-change spike within the pose bracket. Pixel scores
outside that bracket supply a local normal-motion baseline. Ambiguous pairs
of spikes abstain rather than assigning an arbitrary boundary.
"""
    out_width = 480
    out_height = max(1, round(height*out_width/width))
    scale = out_width/width
    mask = np.zeros((out_height, out_width), dtype=np.uint8)
    for x1, y1, x2, y2 in proposal['boxes_before']+proposal['boxes_after']:
        cv2.rectangle(mask, (max(0, int(x1*scale)-2), max(0, int(y1*scale)-2)),
                      (min(out_width-1, int(x2*scale)+2), min(out_height-1, int(y2*scale)+2)), 1, -1)
    mask = mask.astype(bool)
    if not mask.any():
        return dict(accepted=False, reason='empty_image_support')
    previous = None
    scores = {}
    for f, image in enumerate(frames, first_frame):
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (out_width, out_height)).astype(float)
        if previous is not None:
            delta = gray-previous
            delta -= np.median(delta)
            scores[f] = float(np.mean(np.abs(delta[mask])))
        previous = gray
    a, b = proposal['first'], proposal['last']
    inside = [f for f in scores if a < f <= b]
    outside = [v for f, v in scores.items() if not a < f <= b]
    if not inside or len(outside) < 4:
        return dict(accepted=False, reason='insufficient_image_support')
    frame = max(inside, key=scores.get)
    background = float(np.median(outside))
    score = scores[frame]
    ratio = score/max(1., background)
    second = max((v for f, v in scores.items() if f != frame), default=0.)
    accepted = score >= 8. and ratio >= 3. and score >= 2.*second
    return dict(frame=frame, score=score, background=background, ratio=ratio,
                second_peak=second, accepted=accepted,
                reason='source_discontinuity' if accepted else 'no_unique_source_discontinuity', scores=scores)


def detect_temporal_cuts(video: Path, players, fps, width, height):
    proposals = pose_cut_proposals(players, fps)
    if not proposals:
        return [], []
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'cannot read cut evidence from {video}')
    audit = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        margin = max(2, round(.2*fps))
        for proposal in proposals:
            lo = max(0, proposal['first']-margin)
            hi = min(total-1, proposal['last']+margin)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            frames = []
            for _ in range(lo, hi+1):
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError('cannot decode proposed cut support')
                frames.append(image)
            result = refine_cut_frames(frames, lo, proposal, width, height)
            audit.append({**proposal, **result})
    finally:
        cap.release()
    return sorted({p['frame'] for p in audit if p['accepted']}), audit
