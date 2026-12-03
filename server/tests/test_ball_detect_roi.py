import numpy as np

from courtlens.court.calibrate import CourtMapper, calibrate
from courtlens.court.spec import get_spec
from courtlens.pipeline.ball_detect import far_court_roi, merge_far_crop_candidates


def _sample_padel_cal():
    """Synthetic elevated behind-near-glass padel camera calibration."""
    spec = get_spec("padel")
    # Build synthetic projection from a typical behind-court camera (x=5, y=-4, z=3.5)
    import cv2
    w, h = 1920, 1080
    k = np.array([[1400.0, 0, w / 2], [0, 1400.0, h / 2], [0, 0, 1.0]])
    cam = np.array([5.0, -4.0, 3.5])
    # Look toward (5, 11, 0)
    fwd = np.array([0.0, 15.0, -3.5]); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam
    return dict(
        camera_matrix=k.tolist(),
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        rvec=rvec.ravel().tolist(),
        tvec=tvec.ravel().tolist(),
        h_court_from_image=np.linalg.inv(k @ np.column_stack([R[:, :2], tvec])).tolist(),
        h_image_from_court=(k @ np.column_stack([R[:, :2], tvec])).tolist(),
    )


def test_far_court_roi_returns_valid_zoomed_bbox():
    cal = _sample_padel_cal()
    roi = far_court_roi(cal, 1920, 1080)
    assert roi is not None
    x0, y0, x1, y1 = roi
    assert 0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080
    assert (x1 - x0) < 0.85 * 1920


def test_far_court_roi_none_when_uncalibrated():
    assert far_court_roi(None, 1920, 1080) is None
    assert far_court_roi({}, 1920, 1080) is None


def test_merge_far_crop_candidates_filters_near_and_dedupes():
    cal = _sample_padel_cal()
    mapper = CourtMapper(cal)
    roi = far_court_roi(cal, 1920, 1080)
    assert roi is not None
    x0, y0, x1, y1 = roi
    # Project a far-court point (5, 16, 0) into roi coords
    import cv2
    uv, _ = cv2.projectPoints(
        np.array([[5.0, 16.0, 0.0]]),
        np.array(cal["rvec"]), np.array(cal["tvec"]),
        np.array(cal["camera_matrix"]), np.zeros(5),
    )
    fx, fy = float(uv[0, 0, 0]), float(uv[0, 0, 1])
    cx = (fx - x0) * 512.0 / (x1 - x0)
    cy = (fy - y0) * 288.0 / (y1 - y0)
    # 1. Appends new far-court blob scaled by 0.90
    merged = merge_far_crop_candidates([[100.0, 900.0, 0.8]], [(cx, cy, 0.7)], roi, 1920, mapper)
    assert len(merged) == 2
    assert np.isclose(merged[1][2], 0.63, atol=1e-4)
    # 2. Deduplicates against existing full-frame blob within 15px and boosts score
    merged2 = merge_far_crop_candidates([[fx + 2.0, fy - 1.0, 0.3]], [(cx, cy, 0.8)], roi, 1920, mapper)
    assert len(merged2) == 1
    assert np.isclose(merged2[0][2], 0.76, atol=1e-4)
