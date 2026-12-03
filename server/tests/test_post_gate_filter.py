"""Player-context filter behind the live-play gate."""
import json

import numpy as np

from courtlens.pipeline import player_context_filter as pcf


def model_file(tmp_path, thr=0.5):
    n = len(pcf.FEATURES)
    coef = np.zeros(n)
    coef[pcf.FEATURES.index("in_box")] = -10.0  # a ball inside a player box -> false event
    m = dict(features=list(pcf.FEATURES), mean=[0.0] * n, scale=[1.0] * n, coef=coef.tolist(),
             intercept=5.0, threshold=thr)
    path = tmp_path / "gated.json"
    path.write_text(json.dumps(m))
    return path


def inputs():
    n = 120
    pts = [[500.0, 300.0]] * 60 + [[100.0, 100.0]] * 60  # held next to a player in the 2nd half
    track = dict(points=pts, fps=30.0, width=1920)
    pframes = {f: [dict(box=[50, 50, 150, 200])] for f in range(0, n, 3)}
    events = [dict(frame=30, type="hit", confidence=0.9), dict(frame=90, type="floor_bounce", confidence=0.9)]
    return events, track, pframes


def test_drops_events_on_a_player_when_the_gate_ran(tmp_path):
    events, track, pframes = inputs()
    kept, dropped = pcf.post_gate_filter(events, track, pframes, 3, gate_ran=True, path=model_file(tmp_path))
    assert [e["frame"] for e in kept] == [30]
    assert [d["frame"] for d in dropped] == [90] and dropped[0]["features"]["in_box"] == 1.0


def test_noop_without_gate_weights_or_switch(tmp_path, monkeypatch):
    events, track, pframes = inputs()
    path = model_file(tmp_path)
    assert pcf.post_gate_filter(events, track, pframes, 3, gate_ran=False, path=path) == (events, [])
    assert pcf.post_gate_filter(events, track, pframes, 3, gate_ran=True, path=tmp_path / "none.json") == (events, [])
    monkeypatch.setattr(pcf, "POST_GATE_ENABLED", False)
    assert pcf.post_gate_filter(events, track, pframes, 3, gate_ran=True, path=path) == (events, [])


def test_rich_lgbm_post_gate_filter_loads_and_scores():
    if not pcf.POST_GATE_PATH.exists():
        return
    model = pcf.load_filter(pcf.POST_GATE_PATH)
    assert model is not None
    events, track, pframes = inputs()
    track["points_raw"] = track["points"]
    track["accepted"] = [True] * len(track["points"])
    track["segments"] = [[0, len(track["points"]) - 1]]
    track["height"] = 1080
    kept, dropped = pcf.post_gate_filter(
        events, track, pframes, 3, gate_ran=True,
        play_state=(lambda _f: 0.9, 0.45),
    )
    assert len(kept) + len(dropped) == len(events)
