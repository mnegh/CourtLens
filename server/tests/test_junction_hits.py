from courtlens.pipeline.events import propose_segment_junctions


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
                 fps=30.0, width=1920, break_frames=[])
    props = propose_segment_junctions(track, [])
    assert len(props) == 1
    assert props[0]["type"] == "hit"
    assert abs(props[0]["frame"] - 22) <= 1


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
                     fps=30.0, width=1920, break_frames=[22])
    assert propose_segment_junctions(track_cut, []) == []
    # Existing event nearby blocks duplicate proposal
    track_ok = {**track_cut, "break_frames": []}
    assert propose_segment_junctions(track_ok, [{"frame": 23, "type": "hit"}]) == []
