"""Observed contact/departure support for fallback padel serve labels."""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def supported_serves(candidates, hits, track, pframes, stride, confirmed_frames=()):
    """Abstain from first-hit serve labels without a plausible low launch.

    This does not remove hits, change speeds or decide whether play is dead.
    Explicit service sequences and manually supplied events retain precedence.
    Missing evidence is audited as uncertainty, not proof of a non-serve.
    """
    points = track.get('points_raw') or track['points']
    observed = track.get('accepted', [False]*len(points))
    fps = track['fps']
    spans = observation_spans(track, len(points))
    by_frame = {h['frame']: h for h in hits}
    kept, audit = set(), []

    def real(frame):
        return 0 <= frame < len(points) and observed[frame] and points[frame] is not None

    for frame in sorted(candidates):
        hit = by_frame.get(frame, {})
        row = dict(frame=frame, source='inferred', action='retained', reason=None)
        if frame in confirmed_frames:
            row['reason'] = 'confirmed_service_sequence'
        elif hit.get('source', 'auto') != 'auto':
            row['reason'] = 'manual_event_preserved'
        else:
            reason = None
            if not real(frame):
                reason = 'unobserved_contact'
            else:
                ranked = [(racket_distance(points[frame], p), p)
                          for p in nearby_players(pframes, frame, stride)
                          if p.get('pid') and p.get('conf', 0) >= .7
                          and p['box'][3] > p['box'][1]]
                ranked = [(d,p) for d,p in ranked if d is not None]
                if not ranked:
                    reason = 'missing_contact_pose'
                else:
                    distance, player = min(ranked, key=lambda item: item[0])
                    height = player['box'][3]-player['box'][1]
                    body_y = (points[frame][1]-player['box'][1])/height
                    pid = player['pid']
                    row.update(player_id=pid, wrist_distance_body_heights=distance,
                               contact_body_y=body_y)
                    if distance > .6 or not .3 <= body_y <= .9:
                        reason = 'implausible_low_contact'
                    else:
                        span = next(((a,b) for a,b in spans if a <= frame <= b), None)
                        departure = list(range(frame+round(.2*fps), frame+round(.4*fps)+1))
                        separated = []
                        for g in departure:
                            if span is None or g > span[1] or not real(g):
                                continue
                            # Contact establishes identity at high confidence.
                            # A modest body-detection dip during follow-through
                            # need not discard the same player's visible wrists.
                            players = [p for p in nearby_players(pframes, g, stride)
                                       if p.get('pid') == pid and p.get('conf', 0) >= .6]
                            d = racket_distance(points[g], players[0]) if len(players)==1 else None
                            if d is not None:
                                separated.append((g,d))
                        row['departure_frames'] = [g for g,_ in separated]
                        row['departure_wrist_distances'] = [d for _,d in separated]
                        if len(separated) < max(3, .8*len(departure)):
                            reason = 'insufficient_departure_support'
                        elif min(d for _,d in separated) < .4:
                            reason = 'no_sustained_departure'
                        elif any(not real(g) for g in range(frame+1, frame+round(.2*fps)+1)):
                            motion = float(np.linalg.norm(np.asarray(points[separated[-1][0]])
                                                         -points[separated[0][0]]))/height
                            row['post_gap_motion_body_heights'] = motion
                            if motion < .05:
                                reason = 'static_target_after_gap'
            row['reason'] = reason or 'observed_low_contact_and_departure'
            if reason:
                row['action'] = 'withheld'
        if row['action'] == 'retained':
            kept.add(frame)
        audit.append(row)
    return kept, audit
