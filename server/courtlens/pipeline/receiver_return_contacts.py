"""Experimental receiver contacts supported by observed approach and departure.

Retiming and typing are evaluated together. A crouched player's knees are not
a floor-height measurement; ankle clearance, wrist encounter, motion on both
sides and freshly checked service context must instead agree. This is an
inferred contact, not a measured impact time or a reconstructed 3D position.
"""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players
from courtlens.pipeline.departure_contacts import _smooth_departure_wall
from courtlens.pipeline.service_return_observations import service_return_windows
from courtlens.pipeline.trajectory import observation_spans, track_observations


def _arc(times, pixels, frames, contact):
    dt = times[frames] - times[contact]
    design = np.column_stack([np.ones(len(frames)), dt, dt * dt])
    coef = np.linalg.lstsq(design, pixels[frames], rcond=None)[0]
    errors = np.linalg.norm(design @ coef - pixels[frames], axis=1)
    return coef, float(np.sqrt(np.mean(errors ** 2))), float(errors.max())


def _person(player, spec):
    box = np.asarray(player.get('box'), float)
    feet = np.asarray(player.get('feet_court'), float)
    joints = np.asarray(player.get('kps'), float)
    return (box.shape == (4,) and np.isfinite(box).all()
            and box[2] > box[0] and box[3] > box[1]
            and feet.shape == (2,) and np.isfinite(feet).all()
            and 0 < feet[0] < spec.width and 0 < feet[1] < spec.length
            and .7 <= player.get('conf', 0) <= 1
            and joints.shape == (17, 3) and np.isfinite(joints).all()
            # ViTPose peaks are unnormalized; >1 is not a malformed pose.
            and np.all(joints[:, 2] >= 0)
            and max(joints[9:11, 2]) >= .7)


def _reach(point, player):
    wrists = np.asarray(player['kps'])[9:11]
    wrists = wrists[wrists[:, 2] >= .7, :2]
    return float(np.linalg.norm(wrists - point, axis=1).min()
                 / (player['box'][3] - player['box'][1]))


def refine_receiver_returns(events, track, candidates, pframes, stride, spec,
                            boundary_proposals=(), reviewed_frames=()):
    """Return copied events and evidence; never alter tracks or cached proposals.

    Only an existing, non-confident automatic floor/wall event within one source
    frame at 25 fps may change. A weak departure wall must independently pass
    the established continuity check on two windows before joint suppression.
    Every frame is observed, inside one identity, and backed by a raw candidate.
    Multiple admissible times or receivers preserve the existing interpretation.
    """
    windows = service_return_windows(events, track, candidates, pframes, stride,
                                     spec, boundary_proposals)
    if not windows or candidates is None:
        return events, []
    times, pixels, observed = track_observations(track)
    fps, scale = track['fps'], track['width'] / 1920.
    if not np.isfinite(scale) or scale <= 0 or len(candidates) != len(times):
        return events, []
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(times))
    before_count = max(5, round(.16 * fps) + 1)
    after_count = max(8, round(.32 * fps))
    radius = max(1, round(.04 * fps))
    proposals = []
    for index, event in enumerate(events):
        old = event['frame']
        if (event['type'] not in ('floor_bounce', 'wall_bounce')
                or event.get('source', 'auto') != 'auto'
                or not 0 <= event.get('confidence', 0) < .9):
            continue
        matches = []
        for window in windows:
            floor = window['gap_frame']
            if not floor + before_count <= old <= floor + round(1.2 * fps):
                continue
            server = [p for p in nearby_players(pframes, window['serve_frame'], stride)
                      if p.get('pid') == window['service_context']['player_id']]
            if len(server) != 1 or not _person(server[0], spec):
                continue
            server_half = server[0]['feet_court'][1] < spec.length / 2
            for h in range(old - radius, old + radius + 1):
                before = list(range(h - before_count, h))
                after = list(range(h + 1, h + after_count + 1))
                support = before + [h] + after
                if (before[0] <= floor or not any(a <= before[0] and after[-1] <= b for a, b in spans)
                        or not observed[support].all()
                        or not np.allclose(np.diff(times[support]), 1 / fps, rtol=1e-5, atol=1e-8)
                        or any(before[0] <= f <= after[-1] for f in reviewed_frames)):
                    continue
                neighbors = [(i, e) for i, e in enumerate(events)
                             if i != index and before[0] <= e['frame'] <= after[-1]]
                walls = []
                for i, neighbor in neighbors:
                    # A preceding automatic bounce at the first observation
                    # bounds the approach; it is retained, never fitted across.
                    if (neighbor['frame'] == before[0] and neighbor.get('source', 'auto') == 'auto'
                            and neighbor['type'] in ('floor_bounce', 'wall_bounce')):
                        continue
                    checks = [_smooth_departure_wall(neighbor, track['points_raw'], frames, fps, scale)
                              for frames in (after, after[1:])]
                    if any(check is None for check in checks):
                        break
                    walls.append(dict(index=i, previous_event=dict(neighbor), checks=checks))
                else:
                    neighbors = None
                if neighbors is not None:
                    continue
                # This verifies raw provenance of already accepted observations;
                # it does not promote a detector score to contact confidence.
                if any(not any(len(c) == 3 and np.isfinite(c).all() and 0 < c[2] <= 1
                               and np.linalg.norm(np.asarray(c[:2]) - pixels[f]) <= 3 * scale
                               for c in candidates[f]) for f in support):
                    continue
                incoming = [_arc(times, pixels, frames, h) for frames in (before, before[1:])]
                outgoing = [_arc(times, pixels, frames, h) for frames in (after, after[1:])]
                if (any(r > 2 * scale or m > 4 * scale for _, r, m in incoming)
                        or any(r > 1.5 * scale or m > 3 * scale for _, r, m in outgoing)
                        or any(np.linalg.norm(c[0] - pixels[h]) > 12 * scale for c, _, _ in incoming)
                        or any(np.linalg.norm(c[0] - pixels[h]) > 5 * scale for c, _, _ in outgoing)
                        or any(np.linalg.norm(fits[0][0][0] - fits[1][0][0]) > 5 * scale
                               for fits in (incoming, outgoing))):
                    continue
                vi, vo = incoming[0][0][1], outgoing[0][0][1]
                ni, no = np.linalg.norm(vi), np.linalg.norm(vo)
                if min(ni, no) < 96 * scale or no < 192 * scale or np.linalg.norm(vo - vi) < 192 * scale:
                    continue
                angle = float(np.degrees(np.arccos(np.clip(vi @ vo / (ni * no), -1, 1))))
                if angle < 30:
                    continue
                players = nearby_players(pframes, h, stride)
                if len(players) != 4 or not all(_person(p, spec) for p in players):
                    continue
                near = [p for p in players if _reach(pixels[h], p) <= .35]
                if (len(near) != 1 or not near[0].get('pid')
                        or (near[0]['feet_court'][1] < spec.length / 2) == server_half):
                    continue
                receiver = near[0]
                ankles = np.asarray(receiver['kps'])[15:17]
                clearance = float((min(ankles[:, 1]) - pixels[h, 1])
                                  / (receiver['box'][3] - receiver['box'][1]))
                if min(ankles[:, 2]) < .7 or clearance < .2:
                    continue
                distances = []
                for f in before + after:
                    same = [p for p in nearby_players(pframes, f, stride)
                            if p.get('pid') == receiver['pid'] and _person(p, spec)]
                    if len(same) != 1:
                        break
                    distances.append(_reach(pixels[f], same[0]))
                reach = _reach(pixels[h], receiver)
                if (len(distances) != len(before + after) or min(distances[:2]) < .5
                        or min(distances[:2]) - reach < .2 or min(distances[-3:]) < .5
                        or distances[-1] - distances[len(before)] < .3):
                    continue
                matches.append(dict(frame=h, previous_frame=old, from_type=event['type'],
                    to_type='hit', player_id=receiver['pid'], player='near' if receiver['feet_court'][1] < spec.length / 2 else 'far',
                    previous_event=dict(event), serve_frame=window['serve_frame'], floor_frame=floor,
                    observed_frames=support, incoming_rms_px=[r for _, r, _ in incoming],
                    outgoing_rms_px=[r for _, r, _ in outgoing], angle_degrees=angle,
                    ankle_clearance_body_heights=clearance, wrist_distance_body_heights=reach,
                    approach_departure_wrist_distances=distances, source='inferred',
                    departure_walls=walls,
                    reason='observed_service_return_turn_at_unique_receiver_wrist'))
        if len(matches) == 1:
            proposals.append((index, matches[0]))
    result = [dict(e) for e in events]
    audit = []
    removed = set()
    for index, change in proposals:
        # Neither competing proposals nor nearby existing contacts are merged.
        consumed = {index} | {w['index'] for w in change['departure_walls']}
        if any(j != index and (abs(c['frame'] - change['frame']) <= 2 * radius
               or consumed & ({j} | {w['index'] for w in c['departure_walls']})) for j, c in proposals):
            continue
        result[index].update(frame=change['frame'], type='hit',
            confidence=min(result[index].get('confidence', .6), .7),
            player_id=change['player_id'], player=change['player'], court_x=None, court_y=None)
        audit.append({**change, 'departure_walls': [
            {k: v for k, v in wall.items() if k != 'index'} for wall in change['departure_walls']]})
        removed.update(w['index'] for w in change['departure_walls'])
    return sorted([e for i, e in enumerate(result) if i not in removed], key=lambda e: e['frame']), audit
