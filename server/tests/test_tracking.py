import numpy as np
import pytest

from courtlens.pipeline.tracking import build_track

FPS = 60.0
W = 1920


def parabola(n=120, x0=200.0, vx=12.0, y0=300.0, vy=2.0, g=0.25):
    """Simple ballistic path in pixel space, one point per frame."""
    pts = []
    for i in range(n):
        pts.append((x0 + vx * i, y0 + vy * i + 0.5 * g * i * i))
    return pts


def test_smoothing_beats_raw_noise():
    rng = np.random.default_rng(1)
    truth = parabola()
    dets = [[x + rng.normal(0, 3), y + rng.normal(0, 3), 1.0] for x, y in truth]
    points, segments, _, _raw = build_track(dets, W, FPS)
    assert len(segments) == 1
    errs_smooth, errs_raw = [], []
    for f, (tx, ty) in enumerate(truth):
        assert points[f] is not None
        errs_smooth.append(np.hypot(points[f][0] - tx, points[f][1] - ty))
        errs_raw.append(np.hypot(dets[f][0] - tx, dets[f][1] - ty))
    assert np.mean(errs_smooth) < np.mean(errs_raw) * 0.8


def test_outliers_rejected():
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    # Isolated glass-reflection style false positives, far off-track
    for f in (30, 55, 80):
        dets[f] = [dets[f][0] + 700, dets[f][1] - 400, 0.9]
    points, segments, accepted, _raw = build_track(dets, W, FPS)
    for f in (30, 55, 80):
        # Outlier must not survive as the accepted position: either the frame
        # was interpolated (close to truth) or left empty at segment edges.
        if points[f] is not None:
            tx, ty = truth[f]
            assert np.hypot(points[f][0] - tx, points[f][1] - ty) < 50


def test_gaps_interpolated():
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(40, 44):  # 4-frame occlusion gap (≤ MAX_GAP)
        dets[f] = None
    points, segments, _, _raw = build_track(dets, W, FPS)
    assert len(segments) == 1
    for f in range(40, 44):
        assert points[f] is not None
        tx, ty = truth[f]
        assert np.hypot(points[f][0] - tx, points[f][1] - ty) < 25


def test_long_gap_splits_segments():
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(50, 65):  # 15-frame gap: rally pause
        dets[f] = None
    points, segments, _, _raw = build_track(dets, W, FPS)
    assert len(segments) == 2
    assert all(points[f] is None for f in range(50, 65))


def test_wall_bounce_reversal_survives():
    """A sharp horizontal reversal (side-glass bounce) must stay in the track,
    not be rejected as an outlier."""
    pts = []
    x, y, vx = 1800.0, 400.0, 18.0
    for i in range(100):
        pts.append((x, y))
        if x + vx > 1900:  # bounce off right wall
            vx = -vx
        x += vx
        y += 1.5
    dets = [[px, py, 1.0] for px, py in pts]
    points, segments, _, _raw = build_track(dets, W, FPS)
    kept = sum(1 for p in points if p is not None)
    assert kept >= 95  # nearly all frames survive
    # Post-bounce direction must be represented (positions decrease in x)
    xs = [p[0] for p in points if p is not None]
    assert min(xs) < 1500
