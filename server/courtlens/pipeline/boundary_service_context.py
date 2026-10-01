"""Service context from raw feed observations around a supported boundary hit."""
import numpy as np

from courtlens.pipeline.boundary_launch import adjacent_contact_segments
from courtlens.pipeline.racket_wall_conflicts import racket_support
from courtlens.pipeline.service_sequence import service_sequences
from courtlens.pipeline.trajectory import track_observations


def boundary_services(events, track, candidates, pframes, stride, proposals,
                      net_y, serve_depth):
    """Corroborate service preparation without changing any saved ball track.

    Only newly inferred, slow-incoming boundary hits are eligible. Recheck the
    contact against current observations and poses before using raw candidates
    in the server's body region. The complete release/drop/rebound/departure
    test must then pass; a low contact alone does not establish a service start.
    The temporary span supports this context test only, never a speed fit.
    """
    if candidates is None or not track.get('points_raw') or not track.get('segments'):
        return []
    times, pixels, observed = track_observations(track)
    cuts = sorted(set(track.get('break_frames', [])) | set(track.get('identity_break_frames', [])))
    fps, scale = track['fps'], track['width']/1920.
    radius = max(5, round(.16*fps))
    result = []
    for proposal in proposals:
        h = proposal['frame']
        if not proposal.get('evidence', {}).get('service_acceleration'):
            continue
        hits = [e for e in events if e['frame'] == h]
        pair = adjacent_contact_segments(track, h)
        if len(hits) != 1 or hits[0]['type'] != 'hit' or pair is None:
            continue
        a, b, c, d = pair
        first, last = max(0, h-round(1.2*fps)), h+round(.4*fps)
        if (last > d or first > h-radius or len(candidates) <= h
                or any(first < cut <= last for cut in cuts)
                or not np.allclose(np.diff(times[first:last+1]), 1/fps, rtol=1e-5, atol=1e-8)):
            continue
        contact_track = {**track, 'segments': [[a, d]], 'break_frames': cuts}
        support = racket_support(contact_track, hits[0], pframes, stride,
                                 service_geometry=(net_y, serve_depth))
        if support is None or not support.get('service_acceleration'):
            continue
        pid = support['poses'][0]['pid']
        if hits[0].get('player_id') not in (None, pid):
            continue
        player = next(p for p in pframes[support['pose_frame']] if p.get('pid') == pid)
        height = support['poses'][0]['height']
        points, accepted = list(track['points_raw']), list(observed)
        replacements = {}
        for f in range(first, h-radius):
            choices = [v for v in candidates[f]
                       if len(v) == 3 and np.isfinite(v).all() and .6 <= v[2] <= 1
                       and abs(v[0]-pixels[h, 0]) < .5*height
                       and pixels[h, 1]-.5*height < v[1] < player['box'][3]+.1*height]
            if len(choices) != 1:
                continue
            chosen = choices[0]
            if observed[f] and np.linalg.norm(pixels[f]-chosen[:2]) <= 5*scale:
                continue
            points[f], accepted[f] = list(chosen[:2]), True
            replacements[f] = dict(frame=f, xy=list(chosen[:2]), confidence=chosen[2],
                                   previous_xy=pixels[f].tolist() if observed[f] else None)
        if not replacements:
            continue
        temporary = {**track, 'points_raw': points, 'accepted': accepted,
                     'segments': [[first, d]], 'break_frames': cuts}
        # A waist-height release can take about half a second to reach the
        # floor. Keep the ordinary sequence detector's shorter default; use
        # this longer bound only behind the explicit boundary-contact checks.
        contexts = service_sequences(hits, temporary, pframes, stride, net_y,
                                     serve_depth, release_lookback_s=.6)
        for context in contexts:
            if context['player_id'] != pid:
                continue
            used = set(context['release_frames'] + context['descending_frames']
                       + context['rising_frames'] + context['observed_launch_frames'])
            raw_support = [r for f, r in replacements.items() if f in used]
            if not raw_support:
                continue
            # A short, smooth descent must corroborate the feed; region
            # membership alone cannot turn detector distractors into evidence.
            frames = context['descending_frames']
            dt = times[frames]-times[frames[0]]
            design = np.column_stack([np.ones(len(dt)), dt, dt*dt])
            xy = np.asarray([points[f] for f in frames])
            residual = np.linalg.norm(design @ np.linalg.lstsq(design, xy, rcond=None)[0]-xy, axis=1)
            if residual.max() > 4*scale:
                continue
            result.append(dict(context, reason='raw_candidates_support_boundary_service',
                raw_candidate_observations=raw_support, original_segments=[[a, b], [c, d]],
                release_lookback_s=.6, descent_max_error_px=float(residual.max()),
                tracking_modified=False))
    return result
