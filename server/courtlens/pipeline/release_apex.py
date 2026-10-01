"""Suppress a weak airborne-apex wall after an observed wrist departure.

A departure may be a racket stroke or a hand toss. This evidence cannot create
a hit, establish live play, or provide a rally-activity timestamp.
"""
import numpy as np

from courtlens.pipeline.contact_context import racket_distance
from courtlens.pipeline.trajectory import observation_spans, track_observations
from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes


def wrist_distance(point, player):
    """Reject invalid pose geometry before using the shared reach measure."""
    box = np.asarray(player.get('box', []), dtype=float)
    wrists = np.asarray(player.get('kps', [])[9:11], dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all()
            or box[3] <= box[1] or box[2] <= box[0]
            or wrists.ndim != 2 or wrists.shape[1] != 3
            or not np.isfinite(wrists).all()):
        return None
    return racket_distance(point, player)


def filter_release_apexes(events, track, pframes, stride):
    """Require two close-wrist samples followed by sustained observed departure."""
    if not track.get('points_raw') or 'segments' not in track:
        return events, []
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 0:
        raise ValueError('nonnegative integer pose stride required')
    times, pixels, observed = track_observations(track)
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    _, candidates = filter_smooth_wall_apexes(events, bounded)
    spans = observation_spans(bounded, len(times))
    audit = []
    for candidate in candidates:
        f = candidate['frame']
        first, last = candidate['observed_frames'][0], candidate['observed_frames'][-1]
        a, b = next((span for span in spans if span[0] <= first and last <= span[1]))

        def poses(g, pid=None):
            nearby = [j for j in range(max(a, g-stride), min(b, g+stride)+1)
                      if pframes.get(j) and abs(times[j]-times[g]) <= .12+1e-8]
            pos = min(nearby, key=lambda j: (abs(times[j]-times[g]), j)) if nearby else None
            players = pframes.get(pos, [])
            rows = []
            for player in players:
                confidence = player.get('conf')
                if (not player.get('pid') or confidence is None or not np.isfinite(confidence)
                        or confidence < .7 or (pid is not None and player['pid'] != pid)):
                    continue
                distance = wrist_distance(pixels[g], player)
                if distance is not None and np.isfinite(distance):
                    rows.append(dict(pid=player['pid'], frame=g, pose_frame=pos,
                        wrist_distance=distance, height=float(player['box'][3]-player['box'][1])))
            return rows, players

        for h in range(first-3, max(a, first-round(.8*track['fps']))-1, -1):
            if (not .16-1e-8 <= times[f]-times[h] <= .8+1e-8
                    or not observed[h:last+1].all()):
                continue
            # No intervening typed contact, including a same-frame alternative.
            targets = [e for e in events if e['type'] == 'wall_bounce' and e['frame'] == f]
            if len(targets) != 1 or any(e is not targets[0] and h <= e['frame'] <= last for e in events):
                continue
            near, players = poses(h)
            near = [p for p in near if p['wrist_distance'] <= .3]
            if len(near) != 1:
                continue
            launch = near[0]
            pid = launch['pid']
            following, _ = poses(h+1, pid)
            if len(following) != 1 or following[0]['wrist_distance'] > .3:
                continue
            if any(p.get('pid') != pid and (d := wrist_distance(pixels[h], p)) is not None
                   and d <= .3 for p in players):
                continue
            departure = []
            for g in range(first-2, first+1):
                rows, _ = poses(g, pid)
                if len(rows) != 1 or rows[0]['wrist_distance'] < .35:
                    break
                departure.append(rows[0])
            if len(departure) != 3 or np.linalg.norm(pixels[first]-pixels[h]) < .5*launch['height']:
                continue
            audit.append(dict(**candidate, launch_frame=h, player_id=pid,
                launch_pose_frame=launch['pose_frame'], launch_wrist_distance=launch['wrist_distance'],
                close_frames=[launch, following[0]], departure=departure,
                observed_launch_frames=list(range(h, last+1)),
                launch_evidence='observed_wrist_release_without_contact_label'))
            break
    removed = {r['frame'] for r in audit}
    return [e for e in events if not (e['type'] == 'wall_bounce' and e['frame'] in removed
                                    and e.get('source', 'auto') == 'auto')], audit
