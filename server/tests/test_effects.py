"""Effects render: every drawer must survive frame edges, portrait and tiny
frames, and overlapping events, and must actually draw something."""

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.effects.impact import ImpactDrawer
from courtlens.effects.minimap_pip import MinimapPip
from courtlens.effects.pose_overlay import PoseOverlay
from courtlens.effects.scoreboard import ScoreboardDrawer
from courtlens.effects.style import blit, panel_sprite
from courtlens.effects.trail import TrailDrawer, catmull_rom
from courtlens.pipeline.scoring import score_timeline

SHAPES = [(1080, 1920), (1920, 1080), (720, 1280), (90, 160)]


def blank(shape):
    return np.full((*shape, 3), 40, np.uint8)


@pytest.mark.parametrize("shape", SHAPES)
def test_trail_draws_and_clips_at_edges(shape):
    h, w = shape
    pts = [[w * 0.5 + 6 * i, h * 0.5 - 4 * i] for i in range(20)]
    pts += [[-30, -30], [w + 50, h + 50], [w - 1, 0]]  # off-frame / corner
    trail = TrailDrawer(pts, [[0, len(pts) - 1]], w, fps=50)
    for i in range(len(pts)):
        out = trail(blank(shape), i)
        assert out.shape == (h, w, 3)
    assert trail(blank(shape), 10).sum() > blank(shape).sum()
    assert np.array_equal(trail(blank(shape), 999), blank(shape))


def test_catmull_rom_passes_through_points():
    pts = np.array([[0, 0], [10, 5], [20, 0], [30, 8]], float)
    dense = catmull_rom(pts, 4)
    for p in pts:
        assert np.min(np.linalg.norm(dense - p, axis=1)) < 1e-9


@pytest.mark.parametrize("shape", SHAPES)
def test_impacts_and_chips_survive_edges_and_overlap(shape):
    h, w = shape
    events = [
        {"frame": 5, "type": "hit", "x": 2, "y": 2},
        {"frame": 6, "type": "floor_bounce", "x": w - 1, "y": h - 1,
         "call": "OUT"},
        {"frame": 6, "type": "wall_bounce", "x": w / 2, "y": h / 2},
        {"frame": 7, "type": "hit", "x": w / 2 + 3, "y": h / 2 + 2},
        {"frame": 8, "type": "floor_bounce", "x": None, "y": None},
    ]
    shots = [{"hit_frame": 5, "speed_kmh": 123.4},
             {"hit_frame": 7, "speed_kmh": 88.0}]
    drawer = ImpactDrawer(events, shots, w, fps=30)
    changed = False
    for i in range(0, 80):
        out = drawer(blank(shape), i)
        assert out.shape == (h, w, 3)
        changed |= not np.array_equal(out, blank(shape))
    assert changed
    assert np.array_equal(drawer(blank(shape), 4), blank(shape))


def test_scoreboard_shows_zero_zero_then_pulses_winner():
    timeline = score_timeline(["near", "far", "near"])
    rallies = [{"end_frame": 10, "winner": "near"},
               {"end_frame": 20, "winner": "far"},
               {"end_frame": 30, "winner": "near"}]
    board = ScoreboardDrawer(rallies, timeline, 1920, fps=30)
    assert board._score_at(0)[0]["points"] == {"near": "0", "far": "0"}
    assert board._score_at(25)[0] == timeline[1]
    before = board(blank((1080, 1920)), 0)
    assert not np.array_equal(before, blank((1080, 1920)))
    pulse = board(blank((1080, 1920)), 30)
    settled = board(blank((1080, 1920)), 30 + 60)
    assert pulse.sum() > settled.sum()  # the point cell glows, then settles
    assert np.array_equal(
        ScoreboardDrawer([], [], 1920)(blank((1080, 1920)), 5),
        blank((1080, 1920)),
    )


def test_scoreboard_renders_sets_tiebreak_and_final():
    winners = ["near"] * 24 + ["far"] * 24 + ["near"] * 24 * 2
    timeline = score_timeline(winners, best_of=3)
    rallies = [{"end_frame": i, "winner": w} for i, w in enumerate(winners)]
    board = ScoreboardDrawer(rallies, timeline, 1280)
    for i in (30, 60, len(winners) + 5):
        assert board(blank((720, 1280)), i).shape == (720, 1280, 3)


@pytest.mark.parametrize("sport", ["padel", "tennis"])
@pytest.mark.parametrize("shape", SHAPES[:3])
def test_minimap_bounces_ripple_and_fade(sport, shape):
    h, w = shape
    spec = get_spec(sport)
    bounces = [{"frame": 10, "court_x": 3.0, "court_y": 4.0},
               {"frame": 12, "court_x": -40.0, "court_y": 99.0},  # clamped
               {"frame": 14, "court_x": None, "court_y": None}]
    mm = MinimapPip(spec.lines, spec.width, spec.length, bounces, w, h,
                    sport=sport, fps=30)
    empty = mm(blank(shape), 0)
    fresh = mm(blank(shape), 13)
    faded = mm(blank(shape), 10 + 30 * 20)
    assert not np.array_equal(empty, blank(shape))  # the court panel
    assert not np.array_equal(fresh, empty)
    assert np.array_equal(faded, empty)  # old bounces drop off


def test_pose_interpolates_between_samples():
    kps0 = [[100 + j, 200 + 10 * j, 0.9] for j in range(17)]
    kps1 = [[160 + j, 200 + 10 * j, 0.9] for j in range(17)]
    players = {"stride": 4, "frames": {
        "0": [{"pid": "near_a", "kps": kps0, "box": [90, 180, 130, 380],
               "feet_court": [5, 3]}],
        "4": [{"pid": "near_a", "kps": kps1, "box": [150, 180, 190, 380],
               "feet_court": [5, 3]}],
    }}
    pose = PoseOverlay(players, 10.0, 640)
    mid = pose._persons_at(2)[0]
    assert np.allclose(np.asarray(mid["kps"])[:, 0], [130 + j for j in range(17)])
    assert pose._persons_at(50) == []
    for i in range(0, 8):
        out = pose(blank((360, 640)), i)
        assert out.shape == (360, 640, 3)
    assert not np.array_equal(pose(blank((360, 640)), 2), blank((360, 640)))


def test_blit_clips_and_respects_opacity():
    sp = panel_sprite(40, 20, 6, (200, 200, 200), 1.0)
    for x, y in [(-30, -10), (630, 350), (300, 170)]:
        f = blank((360, 640))
        blit(f, sp, x, y)
    f_full, f_half = blank((360, 640)), blank((360, 640))
    blit(f_full, sp, 100, 100)
    blit(f_half, sp, 100, 100, 0.5)
    assert f_full.sum() > f_half.sum() > blank((360, 640)).sum()
