"""Offline recovery of short observation gaps after a verified padel service.

Crop agreement alone cannot establish match-ball identity. Fresh service context,
original track anchors and visible receiver context must all support a branch.
Only actual middle-view detector centroids are returned, never fitted positions.
"""
import numpy as np

from courtlens.pipeline.boundary_service_context import boundary_services
from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.service_sequence import service_sequences
from courtlens.pipeline.temporal_crop_repair import _stable_candidate
from courtlens.pipeline.trajectory import observation_spans, track_observations


def service_return_windows(events, track, candidates, pframes, stride, spec,
                          boundary_proposals=()):
    if (spec.sport != 'padel' or spec.serve_min_from_net is None
            or not track.get('points_raw') or not track.get('segments')
            or not isinstance(stride, int) or stride <= 0):
        return []
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    services = {s['frame']: s for s in service_sequences(events, bounded, pframes,
        stride, spec.length/2, spec.serve_min_from_net)}
    services.update({s['frame']: s for s in boundary_services(events, bounded,
        candidates, pframes, stride, boundary_proposals, spec.length/2, spec.serve_min_from_net)})
    ordered = sorted(events, key=lambda e: e['frame'])
    fps = track['fps']; result = []
    for i, hit in enumerate(ordered[:-1]):
        h = hit['frame']; floor = ordered[i+1]; f = floor['frame']
        if (h not in services or hit['type'] != 'hit' or hit.get('source', 'auto') != 'auto'
                or floor['type'] != 'floor_bounce' or floor.get('source', 'auto') != 'auto'
                or not 0 <= h < f < len(times) or not .4 <= times[f]-times[h] <= 1.5):
            continue
        if any(sum(e['frame'] == frame for e in ordered) != 1 for frame in (h,f)):
            continue
        lo, hi = f-round(.12*fps), f+round(.84*fps)
        if (not observed[f] or not any(a <= h+1 and hi <= b for a,b in spans)
                or not np.allclose(np.diff(times[h:hi+1]), 1/fps, rtol=1e-5, atol=1e-8)):
            continue
        x,y = pixels[f]; w,hh = round(track['width']/3), round(track['height']/2)
        crop = [max(0,min(track['width']-w,round(x-w/2))),
                max(0,min(track['height']-hh,round(y-hh/2))),w,hh]
        result.append(dict(serve_frame=h, gap_frame=f, first_frame=lo, last_frame=hi,
                           crop=crop, service_context=services[h]))
    return result


def recover_service_return_observations(events, track, candidates, pframes, stride,
                                       spec, case, boundary_proposals=()):
    """Return missing observations only; do not replace existing accepted points.

    Require five original anchors spanning 0.16 s, a moving quadratic branch,
    and at most one source-frame extrapolation. The crop branch must agree with
    every original observation and with a fit to those original anchors alone.
    Four confident court players and a unique nearby opponent corroborate the
    receiver context. These gates are heuristics, not calibrated accuracy.
    """
    windows = service_return_windows(events, track, candidates, pframes, stride,
                                     spec, boundary_proposals)
    keys = ('gap_frame','first_frame','last_frame','crop')
    window = next((w for w in windows if all(w[k] == case.get(k) for k in keys)), None)
    if window is None:
        return []
    times, pixels, observed = track_observations(track)
    spans = observation_spans({**track, 'break_frames': list(track.get('break_frames', []))
        + list(track.get('identity_break_frames', []))}, len(times))
    scale = track['width']/1920.
    if not np.isfinite(scale) or scale <= 0:
        return []
    rows = case.get('predictions', [])
    by_frame = {r['frame']: r['views'] for r in rows}
    if len(by_frame) != len(rows):
        return []
    server = [p for p in nearby_players(pframes, window['serve_frame'], stride)
              if p.get('pid') == window['service_context']['player_id']]
    if len(server) != 1 or server[0].get('feet_court') is None:
        return []
    server_feet = np.asarray(server[0]['feet_court'], float)
    if server_feet.shape != (2,) or not np.isfinite(server_feet).all():
        return []
    server_half = server_feet[1] < spec.length/2
    selected = {}; runs = []; run = []
    for f in range(window['first_frame'], window['last_frame']+1):
        views = by_frame.get(f, [])
        valid = (len(views) == 3 and all(v.get('crop') and len(v['crop'][0]) == 3
            and np.isfinite(v['crop'][0]).all() and .5 <= v['crop'][0][2] <= 1 for v in views))
        xy = _stable_candidate(f, views, case['crop'], scale) if valid else None
        if xy is None or (run and np.linalg.norm(xy-selected[run[-1]]) /
                         (times[f]-times[run[-1]]) > 960*scale):
            if run: runs.append(run)
            run = []
        if xy is not None:
            selected[f] = xy; run.append(f)
    if run: runs.append(run)
    result = []
    for frames in runs:
        if not any(a <= frames[0]-2 and frames[-1]+2 <= b for a,b in spans):
            continue
        if any(track['accepted'][f] and not observed[f] for f in frames):
            continue
        if any(e.get('source','auto') != 'auto' and frames[0] <= e['frame'] <= frames[-1]
               for e in events):
            continue
        anchors = [f for f in frames if observed[f]]
        missing = [f for f in frames if not observed[f]]
        if (not missing or len(anchors) < 5 or times[anchors[-1]]-times[anchors[0]] < .16-1e-8
                or any(np.linalg.norm(selected[f]-pixels[f]) > 5*scale for f in anchors)):
            continue
        dt = times[frames]-times[frames[0]]
        design = np.column_stack([np.ones(len(frames)),dt,dt*dt])
        xy = np.asarray([selected[f] for f in frames])
        coef = np.linalg.lstsq(design, xy, rcond=None)[0]
        errors = np.linalg.norm(design@coef-xy, axis=1)
        if (np.sqrt(np.mean(errors**2)) > 1.5*scale or max(errors) > 3*scale
                or np.linalg.norm(xy[-1]-xy[0]) < 12*scale):
            continue
        anchor_indices = [frames.index(f) for f in anchors]
        original = np.linalg.lstsq(design[anchor_indices],pixels[anchors],rcond=None)[0]
        residual = np.linalg.norm(design[anchor_indices]@original-pixels[anchors],axis=1)
        if np.sqrt(np.mean(residual**2)) > 1.5*scale or max(residual) > 3*scale:
            continue
        receiver_ids = []; receiver_context = []
        for f in frames:
            players = nearby_players(pframes,f,stride)
            if len(players) != 4: break
            receivers = []; valid_players = True
            for p in players:
                feet = np.asarray(p.get('feet_court'),float)
                if (not np.isfinite(p.get('conf',0)) or not .7 <= p.get('conf',0) <= 1
                        or feet.shape != (2,) or not np.isfinite(feet).all()
                        or not 0 < feet[0] < spec.width or not 0 < feet[1] < spec.length):
                    valid_players = False; break
                distance = racket_distance(selected[f],p)
                if ((feet[1] < spec.length/2) != server_half
                        and distance is not None and distance <= 2):
                    receivers.append((p.get('pid'),distance))
            if not valid_players or len(receivers) != 1 or receivers[0][0] is None: break
            receiver_ids.append(receivers[0][0])
            receiver_context.append(dict(frame=f,player_id=receivers[0][0],
                                         wrist_distance_body_heights=receivers[0][1]))
        if len(receiver_ids) != len(frames) or len(set(receiver_ids)) != 1:
            continue
        for f in missing:
            if min(abs(times[f]-times[a]) for a in anchors) > 1/track['fps']+1e-8:
                continue
            error = float(np.linalg.norm(design[frames.index(f)]@original-selected[f]))
            if error > 5*scale: continue
            middle = next(v for v in by_frame[f] if v['position'] == 1)
            result.append(dict(frame=f,xy=selected[f].tolist(),confidence=middle['crop'][0][2],
                serve_frame=window['serve_frame'],floor_frame=window['gap_frame'],
                branch_frames=frames,anchor_frames=anchors,original_fit_error_px=error,
                crop_rms_px=float(np.sqrt(np.mean(errors**2))),receiver_context=receiver_context,
                reason='observed_crop_branch_with_service_identity_and_receiver_support'))
    return result
