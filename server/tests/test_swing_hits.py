"""Swing hit proposals: interpolation of stored poses, peak picking, gap rule, attribution."""
import numpy as np

from courtlens.pipeline import swing_hits


class FakeBooster:
    """p(stroke) = a fixed per-frame curve, read from the wrist x coordinate."""

    def predict(self, rows):
        out = np.zeros((len(rows), 4))
        out[:, 0] = np.clip(rows[:, -1], 0, 1)  # forehand column
        return out


def make_inputs(n=120, stride=6):
    track = dict(fps=30.0, points=[[500.0, 300.0]] * n)
    kps = [[100.0 + i, 200.0 + 3 * i, 0.9] for i in range(17)]
    frames = {str(f): [dict(pid="near_a", box=[0, 0, 100, 200], kps=kps)] for f in range(0, n, stride)}
    return track, dict(stride=stride, frames=frames)


def test_enabled_by_default():
    assert swing_hits.ENABLED is True


def test_series_interpolates_between_pose_frames(monkeypatch):
    track, pdata = make_inputs()
    for f, ps in pdata["frames"].items():  # keypoints move 1 px per frame
        ps[0]["kps"] = [[100.0 + int(f), 200.0, 0.9]] * 17
    seen = {}

    def fake_temporal(mid, pairs):
        seen[mid[0, 0]] = pairs
        return np.zeros(3)
    monkeypatch.setattr(swing_hits, "temporal_features", fake_temporal)
    monkeypatch.setattr(swing_hits, "ball_features", lambda *a: np.ones(1))  # fake p = 1
    frames, p, who = swing_hits.swing_series(track, pdata, FakeBooster())
    assert frames == list(range(120))  # 30 fps -> every frame
    # frame 9 lies between pose frames 6 and 12: x interpolates to 109
    assert 109.0 in seen
    before, after = seen[109.0][0]  # span 1 frame
    assert before[0, 0] == 108.0 and after[0, 0] == 110.0
    # past the last pose frame (114) there is nothing to interpolate towards
    assert 214.0 in seen and 215.0 not in seen
    assert who[9] == "near_a"


def test_propose_peaks_gap_and_attribution(monkeypatch):
    track, pdata = make_inputs()
    frames = list(range(120))
    p = np.zeros(120)
    p[30], p[31], p[80], p[100] = 0.97, 0.96, 0.99, 0.5
    monkeypatch.setattr(swing_hits, "swing_series", lambda *a: (frames, p, ["near_a"] * 120))
    out = swing_hits.propose([dict(frame=78, type="floor_bounce")], track, pdata, booster=object())
    # 31 suppressed by NMS around 30; 80 is within GAP_S of the existing event at 78; 100 below threshold
    assert [e["frame"] for e in out] == [30]
    assert out[0]["type"] == "hit" and out[0]["player"] == "near" and out[0]["player_id"] == "near_a"
    assert "court_x" not in out[0]
