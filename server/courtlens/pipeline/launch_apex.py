"""Remove weak smooth-apex wall hypotheses corroborated by a racket launch.

This is image/contact evidence, not a reconstruction of wall distance. It can
also describe a loose-ball feed; it does not establish that a rally is live.
"""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.trajectory import observation_spans
from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes


def filter_launch_apexes(events, track, pframes, stride):
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    _, candidates = filter_smooth_wall_apexes(events, bounded)
    if not candidates:
        return events, []
    points = track.get('points_raw') or track['points']
    accepted, fps = track['accepted'], float(track['fps'])
    spans = observation_spans(bounded, len(points))
    ordered = sorted(events, key=lambda e: e['frame'])

    def pose(frame):
        nearby = [f for f in range(max(0, frame-stride), min(len(points), frame+stride+1))
                  if pframes.get(f)]
        return min(nearby, key=lambda f: (abs(f-frame), f)) if nearby else None

    audit = []
    for candidate in candidates:
        f = candidate['frame']
        first, last = candidate['observed_frames'][0], candidate['observed_frames'][-1]
        launch = next((e for e in reversed(ordered) if e['frame'] < f), None)
        if (launch is None or launch['type'] != 'hit' or not launch.get('player_id')
                or not 0 < f-launch['frame'] <= round(.8*fps)):
            continue
        h, pid = launch['frame'], launch['player_id']
        if not any(a <= h and last <= b for a, b in spans):
            continue
        if not all(accepted[g] and points[g] is not None and np.isfinite(points[g]).all()
                   for g in range(h, last+1)):
            continue
        # A same-frame competing hypothesis is also conflicting evidence.
        target = next(e for e in ordered if e['frame'] == f and e['type'] == 'wall_bounce')
        if any(e is not launch and e is not target and h <= e['frame'] <= last for e in ordered):
            continue
        contact_pose = pose(h)
        players = pframes.get(contact_pose, [])
        same = [p for p in players if p.get('pid') == pid and p.get('conf', 0) >= .7]
        reach = racket_distance(points[h], same[0]) if len(same) == 1 else None
        if reach is None or not np.isfinite(reach) or reach > .6:
            continue
        if any(p.get('pid') != pid and (v := racket_distance(points[h], p)) is not None
               and v <= .3 for p in players):
            continue
        height = same[0]['box'][3]-same[0]['box'][1]
        if not np.isfinite(height) or height <= 0:
            continue
        departure = []
        for g in range(max(h+2, first-2), first+1):
            pos = pose(g)
            same = [p for p in pframes.get(pos, [])
                    if p.get('pid') == pid and p.get('conf', 0) >= .7]
            distance = racket_distance(points[g], same[0]) if len(same) == 1 else None
            if distance is None or not np.isfinite(distance) or distance < .35:
                break
            departure.append(dict(frame=g, pose_frame=pos, wrist_distance=distance))
        if len(departure) < 3 or np.linalg.norm(np.array(points[first])-points[h]) < .5*height:
            continue
        audit.append(dict(**candidate, launch_frame=h, player_id=pid,
                          launch_pose_frame=contact_pose, launch_wrist_distance=reach,
                          departure=departure, observed_launch_frames=list(range(h, last+1)),
                          launch_evidence='continuous_observed_racket_departure'))
    removed = {r['frame'] for r in audit}
    return [e for e in events if not (e['type'] == 'wall_bounce' and e['frame'] in removed
                                    and e.get('source', 'auto') == 'auto')], audit


def rally_activity_frames(events, track, audit):
    """Retain observed activity when a contact hypothesis was disproved.

    A suppressed apex still has a continuously observed launch-to-apex path.
    Its timestamp may support rally grouping, but must not become a collision,
    shot, winner hint, or serve. Recheck support against the current track and
    surviving hits so stale context cannot bridge missing observations or cuts.
    This does not classify a loose-ball feed as live play.
    """
    if not audit:
        return []
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None:
        return []
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    spans = observation_spans(bounded, len(points))
    hits = {e['frame'] for e in events if e['type'] == 'hit'}
    activity = set()
    for row in audit:
        f, h = row.get('frame'), row.get('launch_frame')
        frames = row.get('observed_launch_frames', [])
        if (row.get('launch_evidence') != 'continuous_observed_racket_departure'
                or h not in hits or not frames or not isinstance(f, int)
                or frames[0] != h or not h < f <= frames[-1]
                or frames != list(range(h, frames[-1]+1))):
            continue
        last = frames[-1]
        if not any(a <= h and last <= b for a, b in spans):
            continue
        if all(accepted[g] and points[g] is not None and np.isfinite(points[g]).all()
               for g in frames):
            activity.add(f)
    return sorted(activity)
