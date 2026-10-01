"""Offline continuation of repaired ball identities through raw observations."""
import numpy as np


def continue_path(points, candidates, anchors, last, width, fps):
    """Reconnect only after three consecutive actual observations agree.

    A short beam search spans missing detections and changes of direction.
    If no reconnection is established, return a separate identity boundary;
    never interpolate from the repaired ball into an unsupported old tail.
    """
    scale = width/1920.; end = anchors[-1]
    limit = min(last, end+round(.8*fps))
    observed = [(f, np.asarray(points[f])) for f in anchors]
    beam = [(0., observed, {}, 0, 0)]
    completed = None
    for f in range(end+1, limit+1):
        expanded = []
        for cost, history, selected, gaps, matches in beam:
            (a, pa), (b, pb) = history[-2:]
            velocity = (pb-pa)/(b-a)
            predicted = pb+velocity*(f-b)
            gate = 20*scale*(1+.2*gaps)
            for c in candidates[f]:
                if c[2] < .3:
                    continue
                xy = np.asarray(c[:2]); residual = np.linalg.norm(xy-predicted)
                if residual > gate or np.linalg.norm(xy-pb) > 2400*scale*(f-b)/fps:
                    continue
                agreement = points[f] is not None and np.linalg.norm(xy-points[f]) <= 5*scale
                expanded.append((cost-np.log(c[2])+residual/gate,
                    history+[(f, xy)], {**selected, f: xy}, 0,
                    matches+1 if agreement else 0))
            if gaps < max(1, round(.16*fps)):
                expanded.append((cost+2.5, history, {**selected, f: None}, gaps+1, 0))
        if not expanded:
            break
        beam = sorted(expanded, key=lambda r:r[0])[:32]
        # A runner-up agreement must not force a jump away from a better path.
        if beam[0][4] >= 3:
            completed = beam[0]
            break
    best = completed or beam[0]
    cost, history, selected, _, _ = best
    ambiguous = set()
    for alternative in beam[1:]:
        if alternative[0]-cost > .5: break
        ambiguous.update(f for f, xy in selected.items()
                         if xy is not None and alternative[2].get(f) is not None
                         and np.linalg.norm(xy-alternative[2][f]) > 8*scale)
    selected = {f: None if f in ambiguous else xy for f, xy in selected.items()}
    # An ambiguous terminal observation cannot establish reconnection.
    rejoined = completed is not None and not any(f in ambiguous for f in range(max(selected)-2,max(selected)+1))
    return dict(start_frame=end+1, end_frame=max(selected, default=end),
        rejoined=rejoined, ambiguous_frames=sorted(ambiguous),
        selected={f: None if xy is None else xy.tolist() for f,xy in selected.items()},
        cost=float(cost))


def extend_foot_tails(points, segments, proposals, candidates, width, fps):
    spans = [list(span) for span in segments]; audit = []
    for proposal in proposals:
        anchors = proposal['strong_support_frames'][-3:]
        if not all(points[f] is not None for f in anchors): continue
        index = next(i for i,(s,e) in enumerate(spans) if s <= anchors[-1] <= e)
        first, last = spans[index]
        if anchors[-1] >= last: continue
        result = continue_path(points,candidates,anchors,last,width,fps)
        for f,xy in result['selected'].items():
            points[f] = None if xy is None else np.asarray(xy)
        boundary = result['end_frame']+1
        if not result['rejoined'] and boundary <= last:
            spans[index:index+1] = [[first,boundary-1],[boundary,last]]
            result['identity_boundary'] = boundary
        audit.append(dict(frame=proposal['frame'], **result))
    return spans, audit
