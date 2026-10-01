"""Round-trip test: render known padel keypoints through a synthetic camera,
then check calibrate() recovers geometry that reprojects within tight bounds.
"""

import cv2
import numpy as np
import pytest

from courtlens.court.calibrate import calibrate, image_to_court
from courtlens.court.spec import get_spec

W, H = 1920, 1080


def synthetic_camera():
    """A plausible phone-on-tripod position: behind the near glass, elevated."""
    k = np.array([[1600.0, 0, W / 2], [0, 1600.0, H / 2], [0, 0, 1]])
    # Camera at x=5 (center), y=-4 (4m behind near wall), z=5 (elevated),
    # looking down the court.
    cam_pos = np.array([5.0, -4.0, 5.0])
    look_at = np.array([5.0, 10.0, 0.0])
    fwd = look_at - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.stack([right, down, fwd])  # world -> camera rotation
    tvec = -r @ cam_pos
    rvec, _ = cv2.Rodrigues(r)
    return k, rvec, tvec.reshape(3, 1), cam_pos


def project(xyz, k, rvec, tvec):
    pts, _ = cv2.projectPoints(
        np.asarray(xyz, dtype=np.float64).reshape(-1, 3), rvec, tvec, k, None
    )
    return pts.reshape(-1, 2)


@pytest.fixture
def spec():
    return get_spec("padel")


def make_points(spec, keys, noise_px=0.0, seed=0):
    k, rvec, tvec, _ = synthetic_camera()
    xyz = [spec.keypoints[kid].xyz for kid in keys]
    px = project(xyz, k, rvec, tvec)
    if noise_px:
        rng = np.random.default_rng(seed)
        px = px + rng.normal(0, noise_px, px.shape)
    return {kid: (float(u), float(v)) for kid, (u, v) in zip(keys, px)}


def test_homography_only_four_corners(spec):
    pts = make_points(spec, ["corner_nl", "corner_nr", "corner_fl", "corner_fr"])
    res = calibrate(spec, pts, (W, H))
    # 4 points: homography must exist, pose must not be attempted
    assert res.camera_matrix is None
    # Map the projected far-T back to court coords and compare
    k, rvec, tvec, _ = synthetic_camera()
    t_far_px = project([spec.keypoints["t_far"].xyz], k, rvec, tvec)
    court = image_to_court(res.h_court_from_image, t_far_px)
    assert np.allclose(court[0], (5.0, 16.95), atol=0.02)


def test_full_pose_recovers_camera(spec):
    keys = [
        "corner_nl", "corner_nr", "corner_fl", "corner_fr",
        "service_fl", "service_fr", "t_far", "net_l", "net_r",
        "post_top_l", "glass_top_fl", "glass_top_fr",
    ]
    pts = make_points(spec, keys)
    res = calibrate(spec, pts, (W, H))
    assert res.camera_matrix is not None
    assert res.pose_reproj_error_px < 1.0
    _, _, _, cam_pos = synthetic_camera()
    assert np.allclose(res.camera_position, cam_pos, atol=0.3), res.camera_position
    # Every overlay line (incl. elevated glass-top edges) projected
    assert any(line["elevated"] for line in res.overlay_lines)
    # Point residuals all tiny on noise-free input
    assert max(res.point_errors_px.values()) < 1.0


def test_pose_with_click_noise(spec):
    keys = [
        "corner_nl", "corner_nr", "corner_fl", "corner_fr",
        "service_fl", "service_fr", "t_near", "t_far",
        "post_top_l", "post_top_r", "glass_top_fl", "glass_top_fr",
    ]
    pts = make_points(spec, keys, noise_px=2.0)  # ~human click accuracy
    res = calibrate(spec, pts, (W, H))
    assert res.camera_matrix is not None
    _, _, _, cam_pos = synthetic_camera()
    # Depth (y) and height (z) are the weakly-constrained axes; 1m tolerance
    assert np.allclose(res.camera_position, cam_pos, atol=1.0), res.camera_position
    # Ground mapping should stay accurate to a few cm despite noisy clicks
    k, rvec, tvec, _ = synthetic_camera()
    t_far_px = project([spec.keypoints["t_far"].xyz], k, rvec, tvec)
    court = image_to_court(res.h_court_from_image, t_far_px)
    assert np.allclose(court[0], (5.0, 16.95), atol=0.05)


def test_too_few_points_rejected(spec):
    pts = make_points(spec, ["corner_nl", "corner_nr", "corner_fl"])
    with pytest.raises(ValueError, match="at least 4"):
        calibrate(spec, pts, (W, H))


def test_unknown_keypoint_rejected(spec):
    pts = make_points(spec, ["corner_nl", "corner_nr", "corner_fl", "corner_fr"])
    pts["bogus"] = (1.0, 1.0)
    with pytest.raises(ValueError, match="unknown keypoint"):
        calibrate(spec, pts, (W, H))


def test_radial_coverage_rejects_fold_inside_image_but_allows_one_beyond_it():
    from courtlens.court.calibrate import radial_model_covers_image
    k=np.array([[750.,0,960],[0,750.,540],[0,0,1]])
    assert not radial_model_covers_image(k,[.25,-.71,0,0,0],(1920,1080))
    assert radial_model_covers_image(k,[.018,-.010,0,0,0],(1920,1080))
    assert radial_model_covers_image(k,[0,0,0,0,0],(1920,1080))
    assert radial_model_covers_image(k,[-.124,.071,0,0,0],(1920,1080))


@pytest.mark.parametrize('dist',[[float('nan'),0,0,0,0],[0,0,.1,0,0],[0,0]])
def test_invalid_or_unsupported_radial_parameters_are_not_accepted(dist):
    from courtlens.court.calibrate import radial_model_covers_image
    assert not radial_model_covers_image(np.eye(3),dist,(1920,1080))


def test_reviewed_landmark_omission_retries_folded_lens_without_losing_pose():
    import json
    from pathlib import Path
    from unittest.mock import patch
    from courtlens.court.calibrate import radial_model_covers_image, _project_pose, pose_is_sane
    fixture=json.loads((Path(__file__).parent/'fixtures/amateur_calibration_source.json').read_text())
    points={k:v for k,v in fixture['points'].items() if k!='service_nr'}
    spec=get_spec('padel')
    with patch('courtlens.court.calibrate.radial_model_covers_image',return_value=True):
        before=calibrate(spec,points,tuple(fixture['image_size']))
    after=calibrate(spec,points,tuple(fixture['image_size']))
    assert pose_is_sane(before,spec)  # Old camera-position check missed the fold.
    assert not radial_model_covers_image(before.camera_matrix,before.dist_coeffs,(W,H))
    assert radial_model_covers_image(after.camera_matrix,after.dist_coeffs,(W,H))
    assert after.dist_coeffs[1]==0 and after.camera_matrix is not None
    def heldout_error(result):
        px,_=_project_pose(np.array([spec.keypoints['service_nr'].xyz],float),
            np.array(result.camera_matrix),np.array(result.rvec),np.array(result.tvec),np.array(result.dist_coeffs))
        return np.linalg.norm(px[0]-fixture['points']['service_nr'])
    assert heldout_error(before)>1000
    assert heldout_error(after)<40  # Improved stability, still not accurate enough.


def test_valid_reviewed_lens_fit_is_unchanged_by_coverage_guard():
    import json
    from pathlib import Path
    from unittest.mock import patch
    fixture=json.loads((Path(__file__).parent/'fixtures/amateur_calibration_source.json').read_text())
    with patch('courtlens.court.calibrate.radial_model_covers_image',return_value=True):
        before=calibrate(get_spec('padel'),fixture['points'],(W,H))
    after=calibrate(get_spec('padel'),fixture['points'],(W,H))
    assert after==before
