"""Tennis CourtSpec + sport plumbing: geometry sanity, calibration round-trip,
and no wall_bounce events (tennis has no walls)."""

import cv2
import numpy as np

from courtlens.court.calibrate import calibrate
from courtlens.court.spec import get_spec
from courtlens.pipeline.events import detect_candidates, ray_hits_wall

W, H = 1920, 1080


def tennis_camera(spec):
    k = np.array([[1500.0, 0, W / 2], [0, 1500.0, H / 2], [0, 0, 1]])
    cam_pos = np.array([spec.width / 2, -6.0, 4.0])
    fwd = np.array([spec.width / 2, spec.length / 2, 0.0]) - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.stack([right, down, fwd])
    rvec, _ = cv2.Rodrigues(r)
    tvec = (-r @ cam_pos).reshape(3, 1)
    return k, rvec, tvec


def test_spec_geometry():
    spec = get_spec("tennis")
    assert (spec.width, spec.length) == (10.97, 23.77)
    assert spec.wall_planes == []
    # singles sidelines inside doubles court
    assert spec.keypoints["singles_nl"].xyz[0] == 1.372
    # service line 6.4m from net
    assert abs(spec.keypoints["t_near"].xyz[1] - (23.77 / 2 - 6.40)) < 1e-9
    # net posts stand 0.914 m outside the doubles sidelines
    assert spec.keypoints["net_l"].xyz[0] == -0.914
    assert spec.keypoints["post_top_r"].xyz[0] == spec.width + 0.914
    # lines stay within the court + post extent
    for a, b in spec.lines:
        for p in (a, b):
            assert -1.0 <= p[0] <= spec.width + 1.0
            assert -0.1 <= p[1] <= spec.length + 0.1


def test_tennis_calibration_roundtrip():
    spec = get_spec("tennis")
    k, rvec, tvec = tennis_camera(spec)
    keys = ["corner_nl", "corner_nr", "corner_fl", "corner_fr",
            "service_fl", "service_fr", "t_near", "t_far",
            "post_top_l", "post_top_r"]
    xyz = np.array([spec.keypoints[kk].xyz for kk in keys], dtype=np.float64)
    proj, _ = cv2.projectPoints(xyz, rvec, tvec, k, None)
    pts = {kk: (float(u), float(v)) for kk, (u, v) in zip(keys, proj.reshape(-1, 2))}
    res = calibrate(spec, pts, (W, H))
    assert res.camera_matrix is not None
    assert res.pose_reproj_error_px < 1.0
    assert np.allclose(res.camera_position, [spec.width / 2, -6.0, 4.0], atol=0.3)
    assert res.flipped is False


def test_no_wall_bounces_in_tennis():
    spec = get_spec("tennis")
    k, rvec, tvec = tennis_camera(spec)
    # a kink near the court boundary must never hit a wall (there are none)
    uv, _ = cv2.projectPoints(
        np.array([[0.1, 23.5, 0.5]]), rvec, tvec, k, None
    )
    assert not ray_hits_wall(uv.reshape(2), k, None, rvec, tvec, spec)
