from courtlens.pipeline.event_postprocess import hit_nms, retype_bounces


def ev(frame, typ="hit", conf=0.5, **kw):
    return dict(frame=frame, type=typ, confidence=conf, **kw)


def test_hit_nms_keeps_most_confident_hit_in_window():
    events = [ev(100, conf=0.6), ev(110, conf=0.9), ev(200, conf=0.4)]
    kept, dropped = hit_nms(events, fps=50.0, window_s=0.5)
    assert [e["frame"] for e in kept] == [110, 200]
    assert [e["frame"] for e in dropped] == [100]


def test_hit_nms_ignores_bounces_and_distant_hits():
    events = [ev(100, conf=0.9), ev(105, "floor_bounce", conf=0.99), ev(126, conf=0.2)]
    kept, dropped = hit_nms(events, fps=50.0, window_s=0.5)
    assert [e["frame"] for e in kept] == [100, 105, 126]  # 26 frames = 0.52 s > 0.5 s
    assert dropped == []


def test_hit_nms_missing_confidence_counts_as_zero():
    kept, dropped = hit_nms([ev(100, conf=None), ev(101, conf=0.1)], fps=30.0)
    assert [e["frame"] for e in kept] == [101] and [e["frame"] for e in dropped] == [100]


def test_retype_bounce_with_swing_becomes_attributed_hit():
    series = ([0, 2, 4, 6, 8], [0.1, 0.2, 0.85, 0.3, 0.1], [None, None, "far_a", None, None])
    events = [ev(5, "floor_bounce", player=None, player_id=None, court_x=1.0)]
    out, audit = retype_bounces(events, series, fps=30.0, p_min=0.8, window_s=0.1)
    assert out[0]["type"] == "hit" and out[0]["player_id"] == "far_a" and out[0]["player"] == "far"
    assert out[0]["court_x"] == 1.0
    assert audit == [dict(frame=5, p_swing=0.85, player_id="far_a")]


def test_retype_needs_swing_close_in_time_and_above_threshold():
    series = ([0, 10, 20], [0.95, 0.79, 0.1], ["near_a", "near_a", None])
    events = [ev(10, "floor_bounce"), ev(30, "floor_bounce"), ev(0, "hit")]
    out, audit = retype_bounces(events, series, fps=30.0, p_min=0.8, window_s=0.1)
    assert [e["type"] for e in out] == ["floor_bounce", "floor_bounce", "hit"]  # 0.95 is 10 frames (0.33 s) away
    assert audit == []


def test_retype_without_series_is_noop():
    events = [ev(10, "floor_bounce")]
    assert retype_bounces(events, None, fps=30.0) == (events, [])
