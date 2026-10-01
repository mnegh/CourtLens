"""Recover observed receiver departures from temporally supported candidates.

Detector rank is not ball identity. Original contact-region and later flight
observations constrain a short prefix; all replacements remain actual detector
centroids. This offline helper does not create or retype contacts.
"""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.service_return_observations import service_return_windows
from courtlens.pipeline.trajectory import observation_spans, track_observations


def supported_crop_candidates(frame, views, crop, scale):
    """Keep middle-view candidates with unique support in both other views.

    All three scores must exceed 0.5 and all pairwise distances be at most five
    scaled pixels. Candidates need not be top-ranked. Multiple supported paths
    survive for the caller to resolve; probabilities are never added or averaged.
    """
    if (len(views) != 3 or {v['position'] for v in views} != {0,1,2}
            or any(v['window_start'] != frame-v['position'] for v in views)
            or not np.isfinite(scale) or scale <= 0):
        return []
    if any(len(c) != 3 or not np.isfinite(c).all() or not 0 <= c[2] <= 1
           for v in views for c in v.get('crop', [])):
        return []
    x,y,w,h = crop
    if not np.isfinite(crop).all() or w <= 0 or h <= 0:
        return []
    valid = {v['position']: [(i,c) for i,c in enumerate(v.get('crop',[]))
        if c[2] >= .5 and x+.05*w < c[0] < x+.95*w and y+.05*h < c[1] < y+.95*h]
        for v in views}
    result = []
    for rank,c in valid[1]:
        point = np.asarray(c[:2])
        # Duplicate nearby middle candidates are ambiguous too.
        if sum(np.linalg.norm(np.asarray(v[:2])-point) <= 5*scale for _,v in valid[1]) != 1:
            continue
        supports = {pos: [(i,v) for i,v in valid[pos]
                    if np.linalg.norm(np.asarray(v[:2])-point) <= 5*scale] for pos in (0,2)}
        if any(len(v) != 1 for v in supports.values()):
            continue
        if np.linalg.norm(np.asarray(supports[0][0][1][:2])-supports[2][0][1][:2]) > 5*scale:
            continue
        result.append(dict(xy=list(c[:2]),confidence=c[2],
            ranks={str(pos): rank if pos == 1 else supports[pos][0][0] for pos in (0,1,2)}))
    return result


def receiver_departure_windows(events, track, candidates, pframes, stride, spec,
                              boundary_proposals=()):
    """Extend verified service-return probes within their original identity."""
    windows = service_return_windows(events,track,candidates,pframes,stride,spec,boundary_proposals)
    spans = observation_spans({**track,'break_frames':list(track.get('break_frames',[]))
        +list(track.get('identity_break_frames',[]))},len(track['points_raw'])) if windows else []
    result = []
    for w in windows:
        span = next((a,b) for a,b in spans if a <= w['gap_frame'] <= b)
        result.append(dict(w,last_frame=min(w['gap_frame']+round(1.2*track['fps']),span[1]-2)))
    return result


def _fit(times, xy, frame, frames):
    dt = times[frames]-times[frame]
    design = np.column_stack([np.ones(len(frames)),dt,dt*dt])
    coefficients = np.linalg.lstsq(design,xy,rcond=None)[0]
    errors = np.linalg.norm(design@coefficients-xy,axis=1)
    return coefficients,float(np.sqrt(np.mean(errors**2))),float(max(errors))


def recover_receiver_departures(events, track, candidates, pframes, stride, spec,
                                case, boundary_proposals=()):
    windows = receiver_departure_windows(events,track,candidates,pframes,stride,spec,boundary_proposals)
    keys = ('gap_frame','first_frame','last_frame','crop')
    window = next((w for w in windows if all(w[k] == case.get(k) for k in keys)),None)
    if window is None:
        return []
    times, pixels, observed = track_observations(track)
    rows = case.get('predictions',[]); views = {r['frame']:r['views'] for r in rows}
    if len(views) != len(rows):
        return []
    fps = track['fps']; scale = track['width']/1920.
    lo,hi = window['first_frame'],window['last_frame']
    if not np.allclose(np.diff(times[lo:hi+1]),1/fps,rtol=1e-5,atol=1e-8):
        return []
    supported = {f:supported_crop_candidates(f,views.get(f,[]),case['crop'],scale)
                 for f in range(lo,hi+1)}
    server = [p for p in nearby_players(pframes,window['serve_frame'],stride)
              if p.get('pid') == window['service_context']['player_id']]
    if len(server) != 1 or server[0].get('feet_court') is None:
        return []
    server_half = server[0]['feet_court'][1] < spec.length/2
    prefix = max(1,round(.12*fps)); tail_count = max(4,round(.12*fps)+1)
    before_count = max(5,round(.16*fps)+1)
    proposals = []
    for h in range(max(lo+before_count,window['gap_frame']+before_count),hi-prefix-tail_count+1):
        before = list(range(h-before_count,h)); outgoing = list(range(h+1,h+prefix+tail_count+1))
        anchors = [h]+outgoing[prefix:]
        if not observed[before+anchors].all():
            continue
        if any(e.get('source','auto') != 'auto' and before[0] <= e['frame'] <= outgoing[-1]
               for e in events):
            continue
        # The contact-region observation and later original flight independently
        # constrain the prefix. No proposed replacement enters this fit.
        original,rms,maximum = _fit(times,pixels[anchors],h,anchors)
        if rms > 1.5*scale or maximum > 3*scale:
            continue
        selected = []; old_errors = []; candidate_errors = []
        for f in outgoing:
            dt = times[f]-times[h]; expected = np.array([1,dt,dt*dt])@original
            choices = [c for c in supported[f] if np.linalg.norm(np.asarray(c['xy'])-expected) <= 3*scale]
            if len(choices) != 1: break
            c = choices[0]
            if f in anchors and np.linalg.norm(np.asarray(c['xy'])-pixels[f]) > 5*scale: break
            selected.append(c)
            old_errors.append(float(np.linalg.norm(pixels[f]-expected)) if observed[f] else None)
            candidate_errors.append(float(np.linalg.norm(np.asarray(c['xy'])-expected)))
        if len(selected) != len(outgoing):
            continue
        repairs = [i for i in range(prefix) if not observed[outgoing[i]] or
                   (old_errors[i] >= 6*scale and candidate_errors[i] <= .5*old_errors[i])]
        if not repairs:
            continue
        # Invalid points marked accepted are malformed input, not missing data.
        if any(track['accepted'][f] and not observed[f] for f in outgoing):
            continue
        incoming_fits = [_fit(times,pixels[fs],h,fs) for fs in (before,before[1:])]
        if any(r > 2*scale or m > 4*scale for _,r,m in incoming_fits): continue
        if (np.linalg.norm(incoming_fits[0][0][0]-incoming_fits[1][0][0]) > 5*scale
                or any(np.linalg.norm(c[0]-pixels[h]) > 12*scale for c,_,_ in incoming_fits)):
            continue
        departure = np.asarray([c['xy'] for c in selected])
        fitted,crms,cmax = _fit(times,departure,h,outgoing)
        if crms > 1.5*scale or cmax > 3*scale or np.linalg.norm(fitted[0]-pixels[h]) > 5*scale:
            continue
        vi,vo = incoming_fits[0][0][1],fitted[1]
        ni,no = np.linalg.norm(vi),np.linalg.norm(vo)
        if min(ni,no) < 96*scale or no < 192*scale or np.linalg.norm(vo-vi) < 192*scale: continue
        angle = float(np.degrees(np.arccos(np.clip(vi@vo/(ni*no),-1,1))))
        if angle < 30: continue
        players = nearby_players(pframes,h,stride)
        if len(players) != 4: continue
        near = []
        for p in players:
            feet = np.asarray(p.get('feet_court'),float)
            if (feet.shape != (2,) or not np.isfinite(feet).all()
                    or not .7 <= p.get('conf',0) <= 1 or not 0 < feet[0] < spec.width
                    or not 0 < feet[1] < spec.length): break
            distance = racket_distance(pixels[h],p)
            if distance is not None and distance <= .35: near.append(p)
        else:
            if (len(near) != 1 or near[0].get('pid') is None
                    or (near[0]['feet_court'][1] < spec.length/2) == server_half): continue
            receiver = near[0]; distances = []
            for f,c in zip(outgoing,selected):
                matching = [p for p in nearby_players(pframes,f,stride)
                            if p.get('pid') == receiver['pid'] and .7 <= p.get('conf',0) <= 1]
                if len(matching) != 1: break
                distance = racket_distance(c['xy'],matching[0])
                if distance is None or not np.isfinite(distance): break
                distances.append(float(distance))
            if (len(distances) != len(outgoing) or min(distances[-3:]) < .5
                    or distances[-1]-distances[0] < .3): continue
            proposals.append(dict(contact_candidate_frame=h,serve_frame=window['serve_frame'],
                floor_frame=window['gap_frame'],player_id=receiver['pid'],anchor_frames=anchors,
                incoming_frames=before,outgoing_frames=outgoing,original_fit_rms_px=rms,
                crop_fit_rms_px=crms,angle_degrees=angle,departure_wrist_distances=distances,
                recovered=[dict(frame=outgoing[i],xy=selected[i]['xy'],confidence=selected[i]['confidence'],
                    ranks=selected[i]['ranks'],previous_xy=pixels[outgoing[i]].tolist() if observed[outgoing[i]] else None,
                    old_fit_error_px=old_errors[i],candidate_fit_error_px=candidate_errors[i]) for i in repairs],
                reason='receiver_turn_and_original_anchors_support_observed_departure_candidates'))
    # Overlapping hypotheses must agree on every proposed coordinate. Preserve
    # ambiguity rather than selecting the hypothesis with the most repairs.
    by_frame = {}
    for p in proposals:
        for r in p['recovered']: by_frame.setdefault(r['frame'],[]).append(r['xy'])
    if any(max(np.linalg.norm(np.asarray(a)-b) for a in ps for b in ps) > 3*scale
           for ps in by_frame.values()):
        return []
    return proposals
