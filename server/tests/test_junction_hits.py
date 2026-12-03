import numpy as np

from courtlens.court.spec import get_spec
from courtlens.pipeline.events import (
    clean_tennis_events,
    enforce_floor_geometry,
    propose_segment_junctions,
    stitch_reversal_segments,
)


def test_propose_segment_junctions_recovers_sharp_turn_across_gap():
    n = 60
    pts = [None] * n
    acc = [False] * n
    # Segment 1 (frames 10..19): moving down-right toward (500, 500) at frame 22
    for f in range(10, 20):
        pts[f] = [500.0 - (22 - f) * 15.0, 500.0 - (22 - f) * 10.0]
        acc[f] = True
    # Gap at frames 20..24 (hidden contact at frame 22)
    # Segment 2 (frames 25..34): moving up-left away from (500, 500)
    for f in range(25, 35):
        pts[f] = [500.0 - (f - 22) * 12.0, 500.0 - (f - 22) * 18.0]
        acc[f] = True
    track = dict(points=pts, points_raw=pts, accepted=acc, segments=[[10, 19], [25, 34]],
                 fps=30.0, width=1920, height=1080, break_frames=[])
    props = propose_segment_junctions(track, [])
    assert len(props) == 1
    assert props[0]["type"] == "hit"
    assert abs(props[0]["frame"] - 22) <= 1


def test_propose_segment_junctions_handles_projective_curved_deceleration():
    # Near-court outgoing shot decelerates sharply in image space (quadratic curve)
    # where a 6-point linear fit has >15 px residual.
    n = 60
    pts = [None] * n
    acc = [False] * n
    for f in range(10, 21):
        dt = f - 21
        pts[f] = [400.0 + 25.0 * dt, 900.0 + 10.0 * dt]
        acc[f] = True
    # 2-frame gap (contact around frame 21..22), outgoing quadratic deceleration
    for f in range(23, 33):
        dt = f - 21.5
        pts[f] = [400.0 + 60.0 * dt - 4.0 * dt * dt, 900.0 - 30.0 * dt + 1.8 * dt * dt]
        acc[f] = True
    track = dict(points=pts, points_raw=pts, accepted=acc, segments=[[10, 20], [23, 32]],
                 fps=30.0, width=1080, height=1920, break_frames=[])
    props = propose_segment_junctions(track, [])
    assert len(props) == 1
    assert abs(props[0]["frame"] - 22) <= 2


def test_stitch_reversal_segments_bridges_close_turns_but_not_cuts_or_teleports():
    pts = [None] * 40
    for f in range(5, 16):
        pts[f] = [500.0 + f * 5.0, 500.0]
    for f in range(16, 26):
        pts[f] = [560.0 - (f - 16) * 8.0, 490.0]
    for f in range(27, 36):
        pts[f] = [100.0 + (f - 27) * 5.0, 200.0]  # teleport > 300px away
    track = dict(points_raw=pts, points=pts, segments=[[5, 15], [16, 25], [27, 35]],
                 fps=30.0, width=1920, height=1080, break_frames=[])
    assert stitch_reversal_segments(track) == [[5, 25], [27, 35]]
    # Camera cut blocks stitching
    track_cut = {**track, "break_frames": [16]}
    assert stitch_reversal_segments(track_cut) == [[5, 15], [16, 25], [27, 35]]


def test_enforce_floor_geometry_retypes_airborne_and_drops_invalid_vy():
    class FakeMapper:
        def to_court(self, uv):
            # y > 600 -> on court (5, 5), y <= 600 -> airborne far past court (5, 45)
            return np.array([[5.0, 5.0 if p[1] > 600 else 45.0] for p in uv])

    pts = [None] * 40
    # f=10: valid floor bounce on court (falling -> rising)
    for k, y in zip(range(7, 14), [620, 640, 660, 680, 660, 640, 620]):
        pts[k] = [500.0 + k * 5.0, float(y)]
    # f=20: airborne contact projecting to y=45m (falling -> rising reversal)
    for k, y in zip(range(17, 24), [520, 540, 560, 580, 560, 540, 520]):
        pts[k] = [500.0 + k * 5.0, float(y)]
    # f=30: invalid vertical kinematics on court (accelerating downward)
    for k, y in zip(range(27, 34), [610, 615, 620, 625, 640, 660, 685]):
        pts[k] = [500.0 + k * 5.0, float(y)]
    track = dict(points_raw=pts, points=pts, fps=30.0, width=1920, height=1080)
    evs = [
        {"frame": 10, "type": "floor_bounce", "confidence": 0.9},
        {"frame": 20, "type": "floor_bounce", "confidence": 0.9},
        {"frame": 30, "type": "floor_bounce", "confidence": 0.9},
    ]
    out, _ = enforce_floor_geometry(evs, track, FakeMapper(), get_spec("padel"), "padel")
    assert [(e["frame"], e["type"]) for e in out] == [(10, "floor_bounce"), (20, "hit")]


def test_clean_tennis_events_drops_smooth_arcs_jitter_and_duplicate_hits():
    pts = [None] * 120
    acc = [False] * 120
    # Smooth gravity arc around f=15
    for f in range(5, 25):
        pts[f] = [300.0 + f * 10.0, 500.0 + 0.2 * (f - 15) ** 2]
        acc[f] = True
    # Stationary jitter cluster around f=50
    for f in range(35, 66):
        pts[f] = [700.0 + (f % 2) * 2.0, 400.0 + ((f + 1) % 2) * 2.0]
        acc[f] = True
    # Real sharp hit at f=90 and duplicate at f=98
    for f in range(80, 91):
        pts[f] = [500.0 + (f - 90) * 20.0, 600.0]
        acc[f] = True
    for f in range(91, 110):
        pts[f] = [500.0 - (f - 90) * 22.0, 600.0 - (f - 90) * 12.0]
        acc[f] = True
    track = dict(points_raw=pts, points=pts, accepted=acc, fps=30.0, width=1920, height=1080)
    evs = [
        {"frame": 15, "type": "hit", "confidence": 0.8},
        {"frame": 50, "type": "hit", "confidence": 0.9},
        {"frame": 90, "type": "hit", "confidence": 0.95},
        {"frame": 98, "type": "hit", "confidence": 0.70},
    ]
    out, _ = clean_tennis_events(evs, track)
    assert [e["frame"] for e in out] == [90]


def test_propose_segment_junctions_respects_camera_cuts_and_existing_events():
    n = 60
    pts = [None] * n
    acc = [False] * n
    for f in range(10, 20):
        pts[f] = [500.0 - (22 - f) * 15.0, 500.0 - (22 - f) * 10.0]
        acc[f] = True
    for f in range(25, 35):
        pts[f] = [500.0 - (f - 22) * 12.0, 500.0 - (f - 22) * 18.0]
        acc[f] = True
    # Camera cut inside gap blocks proposal
    track_cut = dict(points=pts, points_raw=pts, accepted=acc, segments=[[10, 19], [25, 34]],
                     fps=30.0, width=1920, height=1080, break_frames=[22])
    assert propose_segment_junctions(track_cut, []) == []
    # Existing event nearby blocks duplicate proposal
    track_ok = {**track_cut, "break_frames": []}
    assert propose_segment_junctions(track_ok, [{"frame": 23, "type": "hit"}]) == []
