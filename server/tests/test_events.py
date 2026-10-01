"""Event detection + speed on a synthetic rally with known ground truth.

Simulates a ball in court coordinates (meters) with a hit, floor bounce and
back-wall bounce, projects to image pixels via a synthetic camera, and checks
detect_candidates finds each event within a small frame tolerance.
"""

import cv2
import numpy as np
import pytest

from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.pipeline.events import detect_candidates


def mapper():
    return CourtMapper({"h_court_from_image": ground_homography()})


def pose4():
    k, rvec, tvec = camera()
    return (k, np.zeros(5), rvec, tvec)

FPS = 60.0
# Frame tolerance for event localization: detection windows (V_SMOOTH etc.)
# scale with fps, so localization precision is constant in real time
# (~±0.1 s), not in frames — at 60fps that is ±6 frames.
TOL = int(3 * FPS / 30.0)
W, H = 1920, 1080
G = 9.81


def camera():
    k = np.array([[1600.0, 0, W / 2], [0, 1600.0, H / 2], [0, 0, 1]])
    cam_pos = np.array([5.0, -4.0, 5.0])
    fwd = np.array([5.0, 10.0, 0.0]) - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.stack([right, down, fwd])
    rvec, _ = cv2.Rodrigues(r)
    tvec = (-r @ cam_pos).reshape(3, 1)
    return k, rvec, tvec


def project(xyz):
    k, rvec, tvec = camera()
    pts, _ = cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 3), rvec, tvec, k, None)
    return pts.reshape(-1, 2)


def ground_homography():
    """Exact image->court homography from the same camera (4 corners)."""
    corners_court = np.array([[0, 0], [10, 0], [10, 20], [0, 20]], dtype=np.float64)
    corners_img = project([(0, 0, 0), (10, 0, 0), (10, 20, 0), (0, 20, 0)])
    h, _ = cv2.findHomography(corners_img, corners_court)
    return h.tolist()


def simulate_rally():
    """Returns (image points list, truth event dict of frame indices)."""
    dt = 1.0 / FPS
    pos = np.array([5.0, 3.0, 1.2])
    vel = np.array([0.3, 11.0, 2.0])
    truth = {}
    pts = []
    n = int(FPS * 3)
    for i in range(n):
        pts.append(tuple(pos))
        vel[2] -= G * dt
        pos = pos + vel * dt
        if pos[2] <= 0.03 and vel[2] < 0:
            pos[2] = 0.03
            vel[2] = -vel[2] * 0.75
            vel[:2] *= 0.9
            truth.setdefault("floor_bounce", i)
        if pos[1] >= 19.9 and vel[1] > 0:
            pos[1] = 19.9
            vel[1] = -vel[1] * 0.75
            truth.setdefault("wall_bounce", i)
        # Player hits it back mid-court after the wall bounce; a real hit
        # changes horizontal direction too (cross-court redirect)
        if (
            "wall_bounce" in truth
            and "hit" not in truth
            and vel[1] < 0
            and pos[1] < 16.0
        ):
            # cross-court redirect: horizontal direction reverses (vx sign flip)
            vel = np.array([-1.8, 8.0, 2.5])
            truth["hit"] = i
    img = project(pts)
    return [(float(u), float(v)) for u, v in img], truth


@pytest.fixture
def rally():
    return simulate_rally()


def test_events_detected_with_calibration(rally):
    points, truth = rally
    n = len(points)
    events = detect_candidates(
        points, [[0, n - 1]], FPS, mapper(), pose=pose4()
    )
    by_type = {}
    for ev in events:
        by_type.setdefault(ev["type"], []).append(ev["frame"])
    # wall and floor bounces must be found AND correctly typed
    for etype in ("wall_bounce", "floor_bounce"):
        tf = truth[etype]
        assert etype in by_type, f"missing {etype} (truth frame {tf}); got {by_type}"
        assert min(abs(f - tf) for f in by_type[etype]) <= TOL, (
            f"{etype}: truth {tf}, detected {by_type[etype]}"
        )
    # A hit must be detected as an event, but hit-vs-floor_bounce typing is
    # genuinely ambiguous monocularly (documented in events.py) — audio boost,
    # player proximity, and the learned classifier resolve it later.
    all_frames = [ev["frame"] for ev in events]
    assert min(abs(f - truth["hit"]) for f in all_frames) <= TOL, (
        f"hit: truth {truth['hit']}, events at {all_frames}"
    )


def test_wall_bounce_not_called_hit(rally):
    points, truth = rally
    n = len(points)
    events = detect_candidates(
        points, [[0, n - 1]], FPS, mapper(), pose=pose4()
    )
    for ev in events:
        if abs(ev["frame"] - truth["wall_bounce"]) <= TOL:
            assert ev["type"] == "wall_bounce"


def test_court_position_attached(rally):
    points, _ = rally
    n = len(points)
    events = detect_candidates(
        points, [[0, n - 1]], FPS, mapper(), pose=pose4()
    )
    assert events
    spec = get_spec("padel")
    for ev in events:
        assert "court_x" in ev
        # positions should be on/near the court footprint
        assert -1.5 <= ev["court_x"] <= spec.width + 1.5
        assert -1.5 <= ev["court_y"] <= spec.length + 1.5


def test_handling_touches_dropped():
    """A player bouncing the ball on the racket between points: >=3
    consecutive same-pid local hits (plus the keepy-up floor bounces
    between them) are dropped; a real rally exchange is untouched."""
    from courtlens.pipeline.events import drop_handling_touches

    fps, width = 25.0, 1920.0
    points = [None] * 400
    # handling at x~300: ball wiggles a few px around the racket
    for f in range(90, 255):  # observed local motion through the final touch
        points[f] = [300.0 + (f % 7), 800.0 + 10 * (f % 3)]
    # rally at 260-320: ball flies across court between hits
    for f in range(255, 330):
        points[f] = [200.0 + 18.0 * (f - 255), 600.0]
    evs = [
        {"frame": 100, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 130, "type": "floor_bounce", "confidence": 0.8},
        {"frame": 150, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 200, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 260, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 300, "type": "hit", "player_id": "far_b", "confidence": 0.9},
    ]
    out, dropped = drop_handling_touches(evs, points, width, fps)
    frames = [ev["frame"] for ev in out]
    assert 100 not in frames and 150 not in frames and 200 not in frames
    assert 130 not in frames  # keepy-up bounce inside the chain span
    assert 260 in frames and 300 in frames  # the real exchange survives
    assert dropped == 4


def test_handling_chain_keeps_launching_serve():
    """The last touch of a handling chain that sends the ball flying (the
    serve after bouncing the ball) is kept."""
    from courtlens.pipeline.events import drop_handling_touches

    fps, width = 25.0, 1920.0
    points = [None] * 400
    for f in range(90, 200):
        points[f] = [300.0 + (f % 7), 800.0]
    for f in range(200, 260):  # serve at 200 launches the ball
        points[f] = [300.0 + 15.0 * (f - 200), 780.0]
    evs = [
        {"frame": 100, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 150, "type": "hit", "player_id": "near_a", "confidence": 0.9},
        {"frame": 200, "type": "hit", "player_id": "near_a", "confidence": 0.9},
    ]
    out, dropped = drop_handling_touches(evs, points, width, fps)
    frames = [ev["frame"] for ev in out]
    assert frames == [200] and dropped == 2
