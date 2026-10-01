"""Offline candidate search across contact windows preceding ankle-path recovery."""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.foot_paths import _pose_at


def search_contact_window(proposal, candidates, pframes, first, last, width, fps, stride=3):
    """Search real candidates backward; missing observations remain missing.

    A racket-local direction change gets a wider motion gate. A confident ankle
    candidate is excluded only for the player implicated by the original shoe
    proposal. This is experimental and requires paired source validation.
    """
    frame = proposal['frame']; scale = width/1920.
    low = max(first, frame-round(.4*fps))
    if low >= frame-4 or frame+1 > last:
        return None
    anchors = [(f, np.asarray(candidates[f][0][:2])) for f in (frame+1, frame)]
    # Each beam row stores cost, chronological-backward observations and gaps.
    beam = [(0., anchors, {}, 0)]
    for f in range(frame-1, low-1, -1):
        pose = _pose_at(pframes, f, stride, first, last)
        players = [p for p in pframes.get(pose, [])
                   if p.get('pid') == proposal['player_id'] and p.get('conf', 0) >= .5]
        if len(players) != 1:
            return None
        player = players[0]; height = player['box'][3]-player['box'][1]
        ankles = [a[:2] for a in player.get('kps', [])[15:17] if a[2] >= .8]
        choices = []
        for c in candidates[f]:
            xy = np.asarray(c[:2])
            if c[2] < .2 or height <= 0:
                continue
            if any(np.linalg.norm(xy-a) <= .16*height for a in ankles):
                continue
            choices.append((xy, c[2]))
        expanded = []
        for cost, observed, selected, gap in beam:
            (b, pb), (a, pa) = observed[-2:]
            velocity = (pa-pb)/(a-b)
            prediction = pa+velocity*(f-a)
            for xy, confidence in choices:
                dt = (a-f)/fps
                if np.linalg.norm(xy-pa) > 2400*scale*dt:
                    continue
                wrist = racket_distance(pa, player)
                local = wrist is not None and wrist <= .5
                gate = (60 if local else 15)*scale*(1+.2*gap)
                residual = float(np.linalg.norm(xy-prediction))
                if residual > gate:
                    continue
                penalty = -np.log(confidence)+residual/gate
                expanded.append((cost+penalty, observed+[(f, xy)],
                                 {**selected, f: xy}, 0))
            if gap < max(1, round(.12*fps)):
                expanded.append((cost+2.5, observed, {**selected, f: None}, gap+1))
        beam = sorted(expanded, key=lambda row: row[0])[:32]
        if not beam:
            return None
    cost, observed, selected, _ = beam[0]
    # Do not resolve two similarly supported, spatially distinct paths by the
    # incidental candidate order. Missing-vs-observed variants are not a second
    # object hypothesis and are handled by the explicit accepted mask.
    ambiguous = set()
    for other_cost, _, alternative, _ in beam[1:]:
        if other_cost-cost > .5:
            break
        ambiguous.update(f for f, xy in selected.items()
                         if xy is not None and alternative[f] is not None
                         and np.linalg.norm(xy-alternative[f]) > 8*scale)
    selected = {f: None if f in ambiguous else xy for f, xy in selected.items()}
    frames = sorted(f for f, xy in selected.items() if xy is not None)
    if len(frames) < 4:
        return None
    # Require an actual incoming branch, not just a few racket-local blobs.
    incoming = [f for f in frames if f < frame-round(.16*fps)
                and any(c[2] >= .8 and np.array_equal(c[:2], selected[f]) for c in candidates[f])]
    if not any(b == a+1 for a, b in zip(incoming, incoming[1:])):
        return None
    return dict(start_frame=frames[0], end_frame=frame-1, cost=float(cost),
                selected={f: None if xy is None else xy.tolist() for f, xy in selected.items()},
                observed_frames=frames, incoming_strong_frames=incoming,
                ambiguous_frames=sorted(ambiguous))
