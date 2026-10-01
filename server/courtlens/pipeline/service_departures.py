"""Restore observed service launches removed inside a ball-handling chain."""
import numpy as np

from courtlens.pipeline.service_sequence import service_sequences
from courtlens.pipeline.trajectory import track_observations


def restore_service_departures(before, after, track, pframes, stride, net_y, serve_depth):
    """Recover existing hits with release/drop/rebound/departure evidence.

    Run after handling suppression so protecting a serve cannot break the chain
    and resurrect its unrelated floor/wall hypotheses. The ordinary downstream
    contact filters still apply. Reference labels never enter this decision.
    """
    if (not track.get('points_raw') or not track.get('segments')
            or 'accepted' not in track or not pframes):
        return after, []
    times, pixels, observed = track_observations(track)
    cuts = sorted(set(track.get('break_frames', [])) | set(track.get('identity_break_frames', [])))
    bounded = {**track, 'break_frames': cuts}
    contexts = service_sequences(before, bounded, pframes, stride, net_y, serve_depth)
    additions, audit = [], []
    for context in contexts:
        frame = context['frame']
        original = [e for e in before if e['frame'] == frame]
        if (len(original) != 1 or original[0]['type'] != 'hit'
                or original[0].get('source', 'auto') != 'auto'
                or any(abs(e['frame'] - frame) <= 3 for e in after + additions)):
            continue
        evidence = sorted(set(context['release_frames'] + context['descending_frames']
                              + context['rising_frames'] + context['observed_launch_frames'] + [frame]))
        first, last = evidence[0], evidence[-1]
        if (not observed[evidence].all()
                or any(first < cut <= last for cut in cuts)
                or not np.allclose(np.diff(times[first:last+1]), 1 / track['fps'],
                                   rtol=1e-5, atol=1e-8)):
            continue
        additions.append(dict(original[0]))
        audit.append(dict(context, recovery_reason='observed_service_removed_by_handling',
                          original_event=dict(original[0]),
                          observed_support=[dict(frame=f, time_s=float(times[f]),
                                                 xy=pixels[f].tolist()) for f in evidence]))
    return sorted(after + additions, key=lambda e: e['frame']), audit
