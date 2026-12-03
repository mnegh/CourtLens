from types import SimpleNamespace

from courtlens.pipeline.strokes import _hitter_box


def test_hitter_box_uses_player_id_when_ball_is_occluded():
    shot = SimpleNamespace(hit_frame=10, player_id="near_a")
    points = [None] * 20
    pframes = {
        9: [
            {"pid": "near_a", "box": [100, 200, 180, 360]},
            {"pid": "far_a", "box": [500, 100, 540, 190]},
        ],
        12: [
            {"pid": "near_a", "box": [110, 205, 190, 365]},
        ],
    }
    # Nearest sampled frame (9 vs 12) for near_a wins even with no ball point
    assert _hitter_box(shot, points, pframes, stride=3) == [100, 200, 180, 360]


def test_hitter_box_prefers_attributed_pid_over_closer_bystander():
    shot = SimpleNamespace(hit_frame=10, player_id="far_a")
    points = [None] * 20
    points[10] = [140.0, 260.0]
    pframes = {
        10: [
            {"pid": "near_a", "box": [100, 200, 180, 360]},  # closer in 2D
            {"pid": "far_a", "box": [500, 100, 540, 190]},
        ],
    }
    assert _hitter_box(shot, points, pframes, stride=3) == [500, 100, 540, 190]


def test_hitter_box_falls_back_to_ball_distance_without_pid():
    shot = SimpleNamespace(hit_frame=10, player_id=None)
    points = [None] * 20
    points[10] = [520.0, 145.0]
    pframes = {
        10: [
            {"pid": "near_a", "box": [100, 200, 180, 360]},
            {"pid": "far_a", "box": [500, 100, 540, 190]},
        ],
    }
    assert _hitter_box(shot, points, pframes, stride=3) == [500, 100, 540, 190]
