import json
import math

import pytest

from courtlens.pipeline import player_context_filter as pcf


def _model(**over):
    n = len(pcf.FEATURES)
    coef = [0.0] * n
    coef[pcf.FEATURES.index("in_box")] = -4.0
    return dict(features=list(pcf.FEATURES), mean=[0.0] * n, scale=[1.0] * n,
                coef=coef, intercept=2.0, threshold=0.5, **over)


def _track(points, fps=30.0):
    return dict(points=points, fps=fps, width=1920)


def test_features_inside_box_and_speed():
    # ball resting inside a player box for the whole window
    pts = [[105.0, 150.0]] * 31
    boxes = {0: [dict(box=[50, 100, 150, 300])]}
    f = pcf.event_features(dict(frame=15, type="hit", confidence=0.9), pts, 30.0, 1920,
                           pcf.boxes_lookup(boxes, 100), [15])
    feats = dict(zip(pcf.FEATURES, f))
    assert feats["is_hit"] == 1.0 and feats["is_floor"] == 0.0
    assert feats["in_box"] == 1.0
    assert feats["speed_pre"] == 0.0 and feats["tracked"] == 1.0
    assert feats["dist_player"] == pytest.approx(math.hypot(5, 50) / 200, abs=1e-6)
    assert feats["near_events"] == 0.0


def test_filter_drops_held_ball_keeps_flight():
    n = 120
    pts = [None] * n
    for i in range(0, 40):  # held: inside the player's box
        pts[i] = [100.0, 200.0]
    for i in range(60, 120):  # in flight far from anyone
        pts[i] = [400.0 + 12 * (i - 60), 300.0]
    pframes = {k: [dict(box=[50, 100, 150, 300])] for k in range(0, n, 3)}
    events = [dict(frame=20, type="hit", confidence=0.6), dict(frame=90, type="floor_bounce", confidence=0.6)]
    kept, dropped = pcf.filter_events(events, _track(pts), pframes, 3, _model())
    assert [e["frame"] for e in kept] == [90]
    assert dropped[0]["frame"] == 20 and dropped[0]["features"]["in_box"] == 1.0


def test_protected_frames_are_never_dropped():
    pts = [[100.0, 200.0]] * 60
    pframes = {k: [dict(box=[50, 100, 150, 300])] for k in range(0, 60, 3)}
    events = [dict(frame=30, type="hit")]
    kept, dropped = pcf.filter_events(events, _track(pts), pframes, 3, _model(), protected={30})
    assert kept == events and dropped == []


def test_load_filter_missing_and_mismatched(tmp_path):
    assert pcf.load_filter(tmp_path / "absent.json") is None
    path = tmp_path / "f.json"
    path.write_text(json.dumps(_model()))
    assert pcf.load_filter(path)["threshold"] == 0.5
    path.write_text(json.dumps({**_model(), "features": ["type"]}))
    with pytest.raises(ValueError):
        pcf.load_filter(path)
