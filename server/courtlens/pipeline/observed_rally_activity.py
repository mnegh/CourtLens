"""Experimental rally continuity from genuine motion on both sides of a gap.

This supplies grouping evidence, never contacts, tracking identities or ball
positions. Smooth motion also occurs during handling: a previously suppressed
hit makes the gap ambiguous and prevents bridging it. Explicit cuts, serve
preparation and terminal contacts remain boundaries.
"""
import numpy as np

from courtlens.pipeline.trajectory import observation_spans, track_observations


def observed_gap_bridges(track, events, *, suppressed_events,
                         boundary_frames=(), quiet_s=2.0):
    """Return supported event pairs and their measured motion audit.

    Call with the current event stage's suppressed candidates, including an
    explicit empty list when there were none. Missing context cannot establish
    continuity. Existing display interpolation is deliberately ignored.
    """
    if (not track.get('points_raw') or not track.get('segments')
            or suppressed_events is None):
        return []
    times, pixels, observed = track_observations(track)
    scale = float(track['width']) / 1920.
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(quiet_s) or quiet_s <= 0:
        return []
    fps = float(track['fps'])
    half = max(4, round(.16 * fps))
    count = max(7, round(.24 * fps) + 1)
    cuts = set(track.get('break_frames', [])) | set(track.get('identity_break_frames', []))
    boundaries = cuts | set(boundary_frames)
    spans = observation_spans({**track, 'break_frames': sorted(cuts)}, len(times))
    ordered = sorted(events, key=lambda e: e['frame'])
    if any(not 0 <= e['frame'] < len(times) for e in ordered):
        return []
    # Bridging must continue an established rally. Otherwise earlier floor or
    # wall detections from serve preparation can be pulled into a newly opened
    # rally merely because a later flight is real. Match segment()'s hit rule.
    groups = []
    for event in ordered:
        f = event['frame']
        if (not groups or times[f] - times[groups[-1][-1]['frame']] > quiet_s
                or any(groups[-1][-1]['frame'] < cut <= f for cut in boundaries)):
            groups.append([])
        groups[-1].append(event)
    established = {e['frame'] for group in groups if any(e['type'] == 'hit' for e in group)
                   for e in group}
    unresolved = {e['frame'] for e in suppressed_events if e['type'] == 'hit'}
    audit = []
    for left, right in zip(ordered, ordered[1:]):
        a, b = left['frame'], right['frame']
        if (times[b] - times[a] <= quiet_s
                or a not in established
                or any(a < f <= b for f in boundaries)
                or any(a <= f <= b for f in unresolved)):
            continue
        support = set()
        windows = []
        for first, last in spans:
            for centre in range(max(a, first + half), min(b, last - half) + 1):
                frames = np.arange(centre - half, centre + half + 1)
                frames = frames[observed[frames]]
                if (len(frames) < count
                        or np.max(np.diff(times[frames])) > .12 + 1e-8
                        or times[frames[-1]] - times[frames[0]] < .24 - 1e-8):
                    continue
                dt = times[frames] - times[centre]
                pos = pixels[frames]
                design = np.column_stack([np.ones(len(dt)), dt, dt * dt])
                coef = np.linalg.lstsq(design, pos, rcond=None)[0]
                err = np.linalg.norm(design @ coef - pos, axis=1)
                rms = float(np.sqrt(np.mean(err ** 2)))
                maximum = float(err.max())
                motion = float(np.linalg.norm(pos[-1] - pos[0]))
                speed = np.linalg.norm(np.diff(pos, axis=0) / np.diff(times[frames])[:, None], axis=1)
                if (rms > 2 * scale or maximum > 4 * scale or motion < 25 * scale
                        or speed.min() < 50 * scale or speed.max() > 3000 * scale):
                    continue
                support.update(int(f) for f in frames if a < f < b)
                windows.append(dict(centre=centre, frames=frames.tolist(),
                                    rms_px=rms, max_error_px=maximum, motion_px=motion))
        supported = sorted(support)
        if not supported:
            continue
        runs = []
        for f in supported:
            if not runs or times[f] - times[runs[-1][-1]] > .12 + 1e-8:
                runs.append([])
            runs[-1].append(f)
        long = [r for r in runs if times[r[-1]] - times[r[0]] >= .48 - 1e-8]
        # Match the existing half-second rally-bound extension at both ends.
        if (not long or times[long[0][0]] - times[a] > .5 + 1e-8
                or times[b] - times[long[-1][-1]] > .5 + 1e-8):
            continue
        maximum_gap = float(np.max(np.diff(times[[a] + supported + [b]])))
        if maximum_gap > quiet_s + 1e-8:
            continue
        audit.append(dict(before=a, after=b, elapsed_s=float(times[b] - times[a]),
                          supported_frames=supported, long_runs=long,
                          largest_remaining_gap_s=maximum_gap, windows=windows))
    return audit
