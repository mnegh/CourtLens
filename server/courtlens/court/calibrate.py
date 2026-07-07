"""Calibration math: clicked image points + CourtSpec → homography and,
when enough points are given, full camera pose (K, R, t).

Pose is the prize: with pose + court dimensions the padel wall planes are
known 3D surfaces (no visual wall detection), and elevated geometry (glass
top, net posts) can be reprojected to validate the calibration visually.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from courtlens.court.spec import CourtSpec

MIN_POINTS_HOMOGRAPHY = 4
MIN_POINTS_POSE = 6


@dataclass
class CalibrationResult:
    # image (u,v) -> court (x,y) on the ground plane, 3x3
    h_court_from_image: list[list[float]]
    h_image_from_court: list[list[float]]
    # Full camera model; None when pose could not be recovered
    camera_matrix: list[list[float]] | None
    rvec: list[float] | None
    tvec: list[float] | None
    camera_position: list[float] | None  # world coords, meters
    pose_reproj_error_px: float | None
    point_errors_px: dict[str, float]  # per clicked point (pose if available, else H)
    overlay_lines: list[dict]  # [{"points": [[u,v],...], "elevated": bool}]


def _project_pose(
    pts3: np.ndarray, k: np.ndarray, rvec: np.ndarray, tvec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (Nx2 image points, N bool mask of points in front of camera)."""
    r, _ = cv2.Rodrigues(rvec)
    cam = (r @ pts3.T + tvec.reshape(3, 1)).T
    in_front = cam[:, 2] > 0.05
    img, _ = cv2.projectPoints(pts3, rvec, tvec, k, None)
    return img.reshape(-1, 2), in_front


def calibrate(
    spec: CourtSpec,
    image_points: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
) -> CalibrationResult:
    """image_points: keypoint id -> (u, v) pixel coords. image_size: (w, h)."""
    unknown = set(image_points) - set(spec.keypoints)
    if unknown:
        raise ValueError(f"unknown keypoint ids: {sorted(unknown)}")

    ground_ids = [k for k in image_points if spec.keypoints[k].xyz[2] == 0.0]
    if len(ground_ids) < MIN_POINTS_HOMOGRAPHY:
        raise ValueError(
            f"need at least {MIN_POINTS_HOMOGRAPHY} ground-plane points, "
            f"got {len(ground_ids)}"
        )

    img_g = np.array([image_points[k] for k in ground_ids], dtype=np.float64)
    court_g = np.array(
        [spec.keypoints[k].xyz[:2] for k in ground_ids], dtype=np.float64
    )
    h_ci, _ = cv2.findHomography(img_g, court_g)  # image -> court
    if h_ci is None:
        raise ValueError("homography estimation failed (degenerate points?)")
    h_ic = np.linalg.inv(h_ci)

    # --- Full pose via single-view calibration with a guessed-then-refined K.
    w, h = image_size
    k_mat = rvec = tvec = None
    pose_err = None
    all_ids = list(image_points)
    if len(all_ids) >= MIN_POINTS_POSE:
        obj = np.array(
            [spec.keypoints[k].xyz for k in all_ids], dtype=np.float32
        ).reshape(1, -1, 3)
        img = np.array(
            [image_points[k] for k in all_ids], dtype=np.float32
        ).reshape(1, -1, 2)
        k_guess = np.array(
            [[1.2 * max(w, h), 0, w / 2], [0, 1.2 * max(w, h), h / 2], [0, 0, 1]],
            dtype=np.float64,
        )
        flags = (
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_PRINCIPAL_POINT
            | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K1
            | cv2.CALIB_FIX_K2
            | cv2.CALIB_FIX_K3
        )
        try:
            err, k_mat, _dist, rvecs, tvecs = cv2.calibrateCamera(
                obj, img, (w, h), k_guess, None, flags=flags
            )
            rvec, tvec, pose_err = rvecs[0], tvecs[0], float(err)
        except cv2.error:
            k_mat = rvec = tvec = None

    # --- Per-point residuals (pose when available, homography otherwise)
    point_errors: dict[str, float] = {}
    if rvec is not None:
        pts3 = np.array([spec.keypoints[k].xyz for k in all_ids], dtype=np.float64)
        proj, _ = _project_pose(pts3, k_mat, rvec, tvec)
        for i, kid in enumerate(all_ids):
            point_errors[kid] = float(
                np.linalg.norm(proj[i] - np.array(image_points[kid]))
            )
    else:
        proj_g = cv2.perspectiveTransform(
            court_g.reshape(-1, 1, 2), h_ic
        ).reshape(-1, 2)
        for i, kid in enumerate(ground_ids):
            point_errors[kid] = float(
                np.linalg.norm(proj_g[i] - np.array(image_points[kid]))
            )

    # --- Overlay lines for the validation view
    overlay: list[dict] = []
    for a, b in spec.lines:
        elevated = a[2] != 0.0 or b[2] != 0.0
        if rvec is not None:
            pts3 = np.array([a, b], dtype=np.float64)
            proj, in_front = _project_pose(pts3, k_mat, rvec, tvec)
            if not in_front.all():
                continue
        elif not elevated:
            ground = np.array([a[:2], b[:2]], dtype=np.float64).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(ground, h_ic).reshape(-1, 2)
        else:
            continue  # can't place elevated lines without pose
        overlay.append(
            {"points": [[float(u), float(v)] for u, v in proj], "elevated": elevated}
        )

    cam_pos = None
    if rvec is not None:
        r, _ = cv2.Rodrigues(rvec)
        cam_pos = (-r.T @ tvec.reshape(3)).tolist()

    return CalibrationResult(
        h_court_from_image=h_ci.tolist(),
        h_image_from_court=h_ic.tolist(),
        camera_matrix=k_mat.tolist() if k_mat is not None else None,
        rvec=rvec.reshape(3).tolist() if rvec is not None else None,
        tvec=tvec.reshape(3).tolist() if tvec is not None else None,
        camera_position=cam_pos,
        pose_reproj_error_px=pose_err,
        point_errors_px=point_errors,
        overlay_lines=overlay,
    )


def image_to_court(
    h_court_from_image: list[list[float]], points_px: np.ndarray
) -> np.ndarray:
    """Map Nx2 image pixels to court-plane meters (assumes points on ground)."""
    h = np.asarray(h_court_from_image, dtype=np.float64)
    return cv2.perspectiveTransform(
        points_px.astype(np.float64).reshape(-1, 1, 2), h
    ).reshape(-1, 2)
