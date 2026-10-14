import numpy as np
import pytest

from courtlens.pipeline.tracking import STATIC_RUN_FRAMES, _cut_static_runs, build_track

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


def test_gap_bridging_scales_with_fps():
    """A 7-frame gap is the same 0.12 s occlusion at 60fps that a 3-4 frame
    gap is at 30fps: bridged at 60fps (MAX_GAP*2), split at 30fps."""
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(50, 57):  # 7 missing frames: > MAX_GAP, <= MAX_GAP*2
        dets[f] = None
    _, segments60, _, _ = build_track(dets, W, 60.0)
    assert len(segments60) == 1
    _, segments30, _, _ = build_track(dets, W, 30.0)
    assert len(segments30) == 2


def test_long_gap_splits_segments():
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(50, 65):  # 15-frame gap: rally pause
        dets[f] = None
    points, segments, _, _raw = build_track(dets, W, FPS)
    assert len(segments) == 2
    assert all(points[f] is None for f in range(50, 65))


def test_faint_candidates_recovered_on_prediction():
    """Frames where the ball only produced a sub-threshold blob are recovered
    when the blob lies on the trajectory prediction."""
    truth = parabola()
    cands: list = [[[x, y, 0.9]] for x, y in truth]
    for f in range(40, 44):  # faint stretch: peak below the 0.5 standalone bar
        x, y = truth[f]
        cands[f] = [[x + 2, y - 1, 0.3]]
    points, segments, accepted, _raw = build_track(cands, W, FPS)
    assert len(segments) == 1
    for f in range(40, 44):
        assert accepted[f]  # recovered as real detections, not interpolation
        tx, ty = truth[f]
        assert np.hypot(points[f][0] - tx, points[f][1] - ty) < 10


def test_faint_candidates_never_seed_or_stray():
    """Sub-threshold blobs far from the prediction (reflections, noise) are
    ignored, and a track never starts from faint blobs alone."""
    truth = parabola()
    cands: list = [[[x, y, 0.9]] for x, y in truth]
    for f in (30, 55):  # faint off-track noise alongside the real ball
        cands[f] = [list(cands[f][0]), [truth[f][0] + 300, truth[f][1] - 200, 0.4]]
    points, _, _, _raw = build_track(cands, W, FPS)
    for f in (30, 55):
        tx, ty = truth[f]
        assert np.hypot(points[f][0] - tx, points[f][1] - ty) < 10

    only_faint = [[[x, y, 0.3]] for x, y in truth]
    points, segments, _, _raw = build_track(only_faint, W, FPS)
    assert segments == []
    assert all(p is None for p in points)


def test_static_capture_cut_from_output():
    """When the ball vanishes and a stationary distractor blob keeps feeding
    the prediction gate, the motionless stretch must be cut from the track."""
    truth = parabola(n=50)
    cands: list = [[[x, y, 0.9]] for x, y in truth]
    sx, sy = truth[-1]
    for _ in range(40):  # static blob (spare ball) right where the track died
        cands.append([[sx + 3, sy + 2, 0.4]])
    points, segments, accepted, _raw = build_track(cands, W, FPS)
    assert sum(1 for f in range(50, 90) if accepted[f]) < STATIC_RUN_FRAMES
    assert all(s_end <= 55 for _s, s_end in segments)


@pytest.mark.parametrize("width", [1280, 1920, 3840])
def test_static_cut_is_resolution_independent(width):
    """The same scene at another resolution must cut the same static stretch:
    a resting blob jitters by a fixed fraction of the frame (2 px at 1920
    width here), which a raw-pixel threshold misses at 4K."""
    k = width / 1920.0
    points = [np.array([100.0 + 20 * i, 300.0]) * k for i in range(20)]
    points += [np.array([500.0 + 2.0 * (i % 2), 300.0]) * k for i in range(12)]
    segments = _cut_static_runs(points, [[0, 31]], 1, k)
    assert segments == [[0, 19]]
    assert all(p is None for p in points[20:])



def corner_path(n=60, hit=30, x0=300.0, y0=800.0, v_in=(20.0, -10.0),
                v_out=(-15.0, -12.0)):
    """Straight in, sharp corner at `hit` (racket contact), straight out."""
    pts = []
    for i in range(n):
        if i <= hit:
            pts.append((x0 + v_in[0] * i, y0 + v_in[1] * i))
        else:
            cx, cy = x0 + v_in[0] * hit, y0 + v_in[1] * hit
            pts.append((cx + v_out[0] * (i - hit), cy + v_out[1] * (i - hit)))
    return pts


def test_corner_gap_inpainted_at_vertex():
    """Occlusion swallowing a racket contact: the fill must reconstruct the
    corner, not cut it with a straight line."""
    truth = corner_path()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(28, 32):  # contact at 30 hidden inside the gap
        dets[f] = None
    points, segments, accepted, raw = build_track(dets, W, FPS)
    assert len(segments) == 1
    for f in range(28, 32):
        assert not accepted[f]  # fills stay marked as interpolation
        tx, ty = truth[f]
        # linear fill would miss the corner frame by ~40px; vertex fill
        # lands within detection-noise distance
        assert np.hypot(raw[f][0] - tx, raw[f][1] - ty) < 8


def test_corner_gap_inpainted_with_noise():
    """Same corner recovery with realistic detection noise on the context."""
    rng = np.random.default_rng(7)
    truth = corner_path()
    dets: list = [
        [x + rng.normal(0, 2), y + rng.normal(0, 2), 1.0] for x, y in truth
    ]
    for f in range(28, 32):
        dets[f] = None
    _points, _segments, _accepted, raw = build_track(dets, W, FPS)
    tx, ty = truth[30]  # the corner frame itself
    assert np.hypot(raw[30][0] - tx, raw[30][1] - ty) < 15


def test_smooth_gap_stays_linear():
    """A gap in smooth ballistic flight must NOT grow a hallucinated corner:
    the fill stays (near-)linear, i.e. close to the true parabola."""
    truth = parabola()
    dets: list = [[x, y, 1.0] for x, y in truth]
    for f in range(40, 44):
        dets[f] = None
    _points, _segments, _accepted, raw = build_track(dets, W, FPS)
    for f in range(40, 44):
        tx, ty = truth[f]
        assert np.hypot(raw[f][0] - tx, raw[f][1] - ty) < 5


def test_double_corner_gap_falls_back_to_linear():
    """Padel wall bounce + strike inside one gap = two corners; a single
    vertex can't represent it, so the fill must be the plain linear one."""
    pts = []
    x, y = 1400.0, 600.0
    vx, vy = 25.0, 5.0
    for i in range(60):
        pts.append((x, y))
        if i == 25:  # glass rebound
            vx = -vx
        if i == 27:  # player strikes the rebound
            vx, vy = -vx * 0.8, -18.0
        x, y = x + vx, y + vy
    dets: list = [[px, py, 1.0] for px, py in pts]
    for f in range(25, 29):  # both corners (25, 27) hidden in one gap
        dets[f] = None
    points, segments, _accepted, raw = build_track(dets, W, FPS)
    assert len(segments) == 1
    a, b = np.array(pts[24]), np.array(pts[29])
    for f in range(25, 29):
        lin = a + (b - a) * ((f - 24) / 5.0)
        assert np.hypot(raw[f][0] - lin[0], raw[f][1] - lin[1]) < 1e-6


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
@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_stationary_lower_rank_candidates_are_removed_without_losing_moving_ball(fps):
    from courtlens.pipeline.tracking import suppress_persistent_candidates
    n = int(fps)
    candidates = [[[100+5*f, 200, .95], [500+(f%3)*.3, 300, .6]] for f in range(n)]
    filtered, dropped = suppress_persistent_candidates(candidates, 1920, fps)
    assert dropped == n
    assert filtered == [[cs[0]] for cs in candidates]


def test_stationary_candidate_memory_is_local_and_does_not_cross_cuts():
    from courtlens.pipeline.tracking import suppress_persistent_candidates
    stationary = [[[100., 200., .8]] for _ in range(14)]
    assert suppress_persistent_candidates(stationary, 1920, 25)[1] == 14
    assert suppress_persistent_candidates(stationary, 1920, 25, [7])[1] == 0
    later = [[] for _ in range(10)] + [[[100+10*f, 200., .9]] for f in range(8)]
    filtered, dropped = suppress_persistent_candidates(stationary+later, 1920, 25)
    assert dropped == 14
    assert filtered[-8:] == later[-8:]  # no global spatial blacklist


def test_slow_drift_is_not_accumulated_into_a_stationary_candidate():
    from courtlens.pipeline.tracking import suppress_persistent_candidates
    candidates = [[[100+f, 200., .9]] for f in range(40)]
    assert suppress_persistent_candidates(candidates, 1920, 25) == (candidates, 0)


def test_min_segment_is_a_duration_not_a_frame_count():
    """A 5-frame blip is 167 ms at 30 fps (kept) but 83 ms at 60 fps (noise)."""
    blip = [[[100.0 + 10 * i, 200.0, 0.9]] for i in range(5)]
    cands = [[] for _ in range(20)] + blip + [[] for _ in range(20)]
    assert build_track(cands, W, 30.0)[1] == [[20, 24]]
    assert build_track(cands, W, 60.0)[1] == []
