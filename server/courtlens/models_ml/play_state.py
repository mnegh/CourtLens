"""Observed ball/pose context for offline live-play classification experiments.

Inputs are automatic ball, pose and contact detections; no reference annotation,
physical speed or rally label enters these features. Identity switches never contribute a ball velocity, and camera cuts
bound every context window. This module is not connected to production gating.
"""
import numpy as np

from courtlens.pipeline.trajectory import observation_spans, track_observations


def _quantiles(values):
    return list(np.quantile(values, [.1, .5, .9])) if len(values) else [np.nan]*3


class PlayStateFeatures:
    def __init__(self, track, players, events):
        self.times, self.xy, self.observed = track_observations(track)
        self.fps = float(track['fps'])
        self.width = float(track['width'])
        if self.width <= 0:
            raise ValueError('invalid image width')
        self.identities = np.full(len(self.xy), -1, dtype=int)
        for i, (a, b) in enumerate(observation_spans(track, len(self.xy))):
            self.identities[a:b+1] = i
        self.cuts = sorted(set([0, len(self.xy)]+list(track.get('break_frames', []))))
        self.players = {int(f): ps for f, ps in players.get('frames', {}).items()}
        self.pose_stride = max(1, int(players.get('stride', 3)))
        self.pose_frames = sorted(self.players)
        self.events = events

    def window(self, frame, radius_s=1.5):
        if not 0 <= frame < len(self.xy):
            raise ValueError('frame outside track')
        lo = max(0, frame-round(radius_s*self.fps), max(c for c in self.cuts if c <= frame))
        hi = min(len(self.xy)-1, frame+round(radius_s*self.fps),
                 min(c for c in self.cuts if c > frame)-1)
        duration = max(1/self.fps, self.times[hi]-self.times[lo])
        observed = np.flatnonzero(self.observed[lo:hi+1])+lo
        features = dict(context_seconds=duration, ball_coverage=len(observed)/(hi-lo+1))
        if len(observed):
            coords = self.xy[observed]/self.width
            spread = np.quantile(coords, .9, axis=0)-np.quantile(coords, .1, axis=0)
            features.update(ball_x_spread=float(spread[0]), ball_y_spread=float(spread[1]))
        else:
            features.update(ball_x_spread=np.nan, ball_y_spread=np.nan)
        pairs = [(a, b) for a, b in zip(observed[:-1], observed[1:])
                 if self.identities[a] >= 0 and self.identities[a] == self.identities[b]
                 and self.times[b]-self.times[a] <= .12+1e-8]
        velocities = [(self.xy[b]-self.xy[a])/self.width/(self.times[b]-self.times[a]) for a, b in pairs]
        for key, values in [('ball_speed', [np.linalg.norm(v) for v in velocities]),
                            ('ball_vx_abs', [abs(v[0]) for v in velocities]),
                            ('ball_vy_abs', [abs(v[1]) for v in velocities])]:
            for q, value in zip(['p10', 'p50', 'p90'], _quantiles(values)):
                features[f'{key}_{q}'] = float(value)
        valid_ids = self.identities[observed]
        valid_ids = valid_ids[valid_ids >= 0]
        _, counts = np.unique(valid_ids, return_counts=True)
        features['identity_count_per_s'] = len(counts)/duration
        features['dominant_identity_fraction'] = float(max(counts)/len(observed)) if len(counts) else np.nan
        features['velocity_coverage'] = len(pairs)/max(1, hi-lo)

        pose_frames = [g for g in self.pose_frames if lo <= g <= hi]
        player_counts, wrist_distances, ankle_distances = [], [], []
        body_motion, wrist_motion = [], []
        previous = {}
        for g in pose_frames:
            players = self.players[g]
            player_counts.append(len(players))
            ball_frames = [j for j in range(max(lo, g-round(.04*self.fps)),
                                            min(hi, g+round(.04*self.fps))+1) if self.observed[j]]
            ball_frame = min(ball_frames, key=lambda j: (abs(j-g), j)) if ball_frames else None
            near_wrists, near_ankles = [], []
            current = {}
            for player in players:
                x1, y1, x2, y2 = player['box']
                height = y2-y1
                if height <= 0:
                    continue
                center = np.array([(x1+x2)/2, (y1+y2)/2])
                kps = player.get('kps', [])
                wrists = [(i, np.asarray(k[:2])) for i, k in enumerate(kps[9:11]) if k[2] >= .5]
                ankles = [np.asarray(k[:2]) for k in kps[15:17] if k[2] >= .5]
                if ball_frame is not None:
                    near_wrists.extend(np.linalg.norm(self.xy[ball_frame]-w)/height for _, w in wrists)
                    near_ankles.extend(np.linalg.norm(self.xy[ball_frame]-a)/height for a in ankles)
                pid = player.get('pid')
                if pid is None:
                    continue
                relative = {i: (w-center)/height for i, w in wrists}
                if pid in previous:
                    pg, pc, ph, pw = previous[pid]
                    dt = self.times[g]-self.times[pg]
                    if 0 < dt <= .24:
                        body_motion.append(np.linalg.norm(center-pc)/((height+ph)/2)/dt)
                        wrist_motion.extend(np.linalg.norm(relative[i]-pw[i])/dt for i in relative.keys() & pw.keys())
                current[pid] = (g, center, height, relative)
            previous = current
            if near_wrists: wrist_distances.append(min(near_wrists))
            if near_ankles: ankle_distances.append(min(near_ankles))
        features['pose_coverage'] = min(1., sum(bool(self.players[g]) for g in pose_frames)
                                        /max(1., (hi-lo+1)/self.pose_stride))
        for key, values in [('players', player_counts), ('wrist_distance', wrist_distances),
                            ('ankle_distance', ankle_distances), ('body_motion', body_motion),
                            ('wrist_motion', wrist_motion)]:
            for q, value in zip(['p10', 'p50', 'p90'], _quantiles(values)):
                features[f'{key}_{q}'] = float(value)
        features['ball_near_wrist_fraction'] = float(np.mean(np.asarray(wrist_distances) < .15)) if wrist_distances else np.nan
        features['ball_near_ankle_fraction'] = float(np.mean(np.asarray(ankle_distances) < .15)) if ankle_distances else np.nan
        for kind in ['hit', 'floor_bounce', 'wall_bounce']:
            features[f'{kind}_per_s'] = sum(e['type'] == kind and lo <= e['frame'] <= hi
                                          and e.get('source', 'auto') == 'auto' for e in self.events)/duration
        return features
