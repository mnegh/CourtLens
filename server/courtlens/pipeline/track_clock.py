"""The observation clock shared by shot and trajectory estimators."""
import numpy as np


def track_timestamps(track, count):
    """Return one finite, increasing timestamp per frame; never repair a clock.

    Ingest normally produces constant-frame-rate video. Explicit timestamps,
    when present, take precedence over its nominal FPS, including clock origin.
    """
    fps = float(track['fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('invalid video fps')
    times = np.asarray(track.get('timestamps_s', np.arange(count)/fps), dtype=float)
    if times.shape != (count,):
        raise ValueError('track timestamps length/shape mismatch')
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('track timestamps must increase strictly')
    return times
