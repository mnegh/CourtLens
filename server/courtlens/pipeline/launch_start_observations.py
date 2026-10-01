"""Schedule source probes around observed flights beginning near a back-court wrist.

This fills a discovery gap: contact-based recovery cannot examine a launch for
which neither a hit nor a contact observation survived tracking. A scheduled
window is not a recovered ball, racket impact or serve classification.
"""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players
from courtlens.pipeline.receiver_return_contacts import _person, _reach
from courtlens.pipeline.receiver_departure_observations import supported_crop_candidates
from courtlens.pipeline.trajectory import observation_spans, track_observations


def launch_start_windows(track, candidates, events, pframes, stride, spec):
    """Return annotation-free windows; preserve all inputs and tracker identities.

    The existing first eight observations must describe a smooth, departing
    image arc. A unique reliable wrist and known local player identity provide
    crop context. Earlier frames are only requested for detector inspection;
    they are not attached to the outgoing identity or treated as observations.
    """
    if spec.serve_min_from_net is None or not track.get('points_raw'):
        return []
    times, pixels, observed = track_observations(track)
    fps, width, height = track['fps'], track['width'], track['height']
    scale = width/1920.
    if (not np.isfinite([width, height]).all() or min(width, height) <= 0
            or len(candidates) != len(times)):
        return []
    cuts = list(track.get('break_frames', []))+list(track.get('identity_break_frames', []))
    spans = observation_spans({**track, 'break_frames': cuts}, len(times))
    result = []
    for start, end in spans:
        frames = list(range(start, start+max(8, round(.28*fps)+1)))
        if frames[-1] > end or not observed[frames].all():
            continue
        dt = times[frames]-times[start]
        if np.ptp(dt) < .24 or np.max(np.diff(dt)) > .12:
            continue
        first = int(np.searchsorted(times, times[start]-.8-1e-8, side='left'))
        last = frames[-1]
        if (first < 2 or last >= len(times)-2 or times[start]-times[first] < .7
                or any(first-2 < f <= last+2 for f in cuts)
                or any(first <= e['frame'] <= last and e.get('source', 'auto') != 'auto' for e in events)
                or any(abs(times[e['frame']]-times[start]) <= .16+1e-8
                       for e in events if 0 <= e['frame'] < len(times))):
            continue
        if any(not any(len(c) == 3 and np.isfinite(c).all() and .5 <= c[2] <= 1
                       and np.linalg.norm(np.asarray(c[:2])-pixels[f]) <= 3*scale
                       for c in candidates[f]) for f in frames):
            continue
        design = np.column_stack([np.ones(len(dt)), dt, dt*dt])
        coef = np.linalg.lstsq(design, pixels[frames], rcond=None)[0]
        errors = np.linalg.norm(design@coef-pixels[frames], axis=1)
        rms = float(np.sqrt(np.mean(errors**2)))
        if rms > 2*scale or errors.max() > 4*scale or np.linalg.norm(coef[1]) < 96*scale:
            continue
        players = [p for p in nearby_players(pframes, start, stride) if _person(p, spec)]
        near = [p for p in players if _reach(pixels[start], p) <= .65]
        if len(near) != 1 or not near[0].get('pid'):
            continue
        player = near[0]
        body_height = player['box'][3]-player['box'][1]
        relative_y = (pixels[start, 1]-player['box'][1])/body_height
        if (abs(player['feet_court'][1]-spec.length/2) < spec.serve_min_from_net
                or not .2 <= relative_y <= .85):
            continue
        # Scheduling needs a reliable crop anchor, not a reconstructed player
        # trajectory. Measure departure from this one observed wrist context;
        # later missing/weak person detections are precisely something a source
        # probe may investigate. These distances cannot establish an impact.
        reaches = [_reach(pixels[f], player) for f in frames]
        if (min(reaches[-3:]) < 1.
                or reaches[-1]-reaches[0] < .8
                or np.linalg.norm(pixels[frames[-1]]-pixels[start]) < body_height):
            continue
        crop_width, crop_height = round(width/3), round(height/2)
        cx, cy = pixels[start]
        crop = [max(0, min(width-crop_width, round(cx-crop_width/2))),
                max(0, min(height-crop_height, round(cy-crop_height/2))), crop_width, crop_height]
        result.append(dict(start_frame=start, first_frame=first, last_frame=last,
            crop=crop, player_id=player['pid'], observed_frames=frames,
            original_span=[start, end], image_arc_rms_px=rms,
            image_arc_max_error_px=float(errors.max()), reference_wrist_distances=reaches,
            source='probe_proposal', event_type=None, metric_speed_kmh=None,
            reason='observed_flight_start_near_unique_back_court_wrist'))
    return result


def recover_launch_start_prefixes(track, candidates, events, pframes, stride, spec, case):
    """Propose actual missing prefix observations, without joining identities.

    All original flight anchors must have corresponding three-view crop
    observations. Three fits (all anchors, drop first, drop last) constrain at
    most 0.08 seconds of earlier detector centroids. Fitted points are never
    observations. Contact timing and the identity of the striker remain open.
    """
    keys = ('start_frame', 'first_frame', 'last_frame', 'crop')
    matches = [w for w in launch_start_windows(track, candidates, events, pframes, stride, spec)
               if all(w[k] == case.get(k) for k in keys)]
    if len(matches) != 1:
        return []
    window = matches[0]
    rows = case.get('predictions', [])
    views = {r['frame']: r['views'] for r in rows}
    if len(views) != len(rows):
        return []
    times, pixels, observed = track_observations(track)
    start, frames = window['start_frame'], window['observed_frames']
    scale = track['width']/1920.
    anchors = {}
    for f in frames:
        choices = [c for c in supported_crop_candidates(f, views.get(f, []), case['crop'], scale)
                   if np.linalg.norm(np.asarray(c['xy'])-pixels[f]) <= 5*scale]
        if len(choices) != 1:
            return []
        anchors[f] = choices[0]
    fits = []
    for subset in (frames, frames[1:], frames[:-1]):
        dt = times[subset]-times[start]
        design = np.column_stack([np.ones(len(dt)), dt, dt*dt])
        xy = np.asarray([anchors[f]['xy'] for f in subset])
        coef = np.linalg.lstsq(design, xy, rcond=None)[0]
        errors = np.linalg.norm(design@coef-xy, axis=1)
        if np.sqrt(np.mean(errors**2)) > 1.5*scale or errors.max() > 3*scale:
            return []
        fits.append(coef)
    proposals = []
    for f in range(start-1, window['first_frame']-1, -1):
        if times[start]-times[f] > .08+1e-8 or observed[f] or track['accepted'][f]:
            break
        dt = times[f]-times[start]
        expected = np.asarray([np.array([1, dt, dt*dt])@coef for coef in fits])
        if np.max(np.linalg.norm(expected[:, None]-expected[None, :], axis=2)) > 4*scale:
            break
        choices = [c for c in supported_crop_candidates(f, views.get(f, []), case['crop'], scale)
                   if np.max(np.linalg.norm(expected-np.asarray(c['xy']), axis=1)) <= 4*scale]
        if len(choices) != 1:
            break
        proposals.append(dict(frame=f, **choices[0], original_span=window['original_span'],
            anchor_frames=frames, expected_xy=expected.tolist(),
            event_type=None, metric_speed_kmh=None,
            evidence='observed_outgoing_anchors_and_three_crop_views',
            note='Actual detector centroid only; no identity merge or inferred contact.'))
    return sorted(proposals, key=lambda row: row['frame'])
