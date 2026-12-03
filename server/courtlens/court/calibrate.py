"""Calibration math: clicked image points + CourtSpec → homography and,
when enough points are given, full camera pose (K, dist, R, t).

Real phone footage is wide-angle: radial distortion (k1, k2) is estimated
whenever enough points exist, and all image→court mapping goes through the
distortion-aware camera model. Clicks are human: points whose reprojection
error is wildly inconsistent with the rest are dropped automatically and
reported back so the UI can flag them.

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
MIN_POINTS_DISTORTION = 10  # need redundancy before freeing k1/k2
MIN_POINTS_FREE_PP = 14  # broadcast crops shift the principal point off-center
OUTLIER_FACTOR = 4.0  # drop points with error > factor * median
MAX_DROP_FRAC = 0.34  # never drop more than a third of the clicks


@dataclass
class CalibrationResult:
    # image (u,v) -> court (x,y) on the ground plane, 3x3 (undistorted space)
    h_court_from_image: list[list[float]]
    h_image_from_court: list[list[float]]
    # Full camera model; None when pose could not be recovered
    camera_matrix: list[list[float]] | None
    dist_coeffs: list[float] | None
    rvec: list[float] | None
    tvec: list[float] | None
    camera_position: list[float] | None  # world coords, meters
    pose_reproj_error_px: float | None
    point_errors_px: dict[str, float]  # per clicked point (pose if available, else H)
    dropped_points: list[str]  # clicks rejected as outliers
    overlay_lines: list[dict]  # [{"points": [[u,v],...], "elevated": bool}]
    flipped: bool = False  # near/far labels mirrored to put the camera on the near side


def _project_pose(
    pts3: np.ndarray,
    k: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    dist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (Nx2 image points, N bool mask of points in front of camera)."""
    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    cam = (r @ pts3.T + np.asarray(tvec, dtype=np.float64).reshape(3, 1)).T
    in_front = cam[:, 2] > 0.05
    img, _ = cv2.projectPoints(
        pts3, np.asarray(rvec, dtype=np.float64),
        np.asarray(tvec, dtype=np.float64), np.asarray(k, dtype=np.float64),
        np.asarray(dist, dtype=np.float64) if dist is not None else None,
    )
    return img.reshape(-1, 2), in_front


def _calibrate_pose(
    spec: CourtSpec,
    image_points: dict,
    image_size: tuple[int, int],
):
    """Single-view calibrateCamera; frees k1/k2 when enough points."""
    w, h = image_size
    ids = list(image_points)
    obj = np.array([spec.keypoints[k].xyz for k in ids], dtype=np.float32)
    img = np.array([image_points[k] for k in ids], dtype=np.float32)
    k_guess = np.array(
        [[1.2 * max(w, h), 0, w / 2], [0, 1.2 * max(w, h), h / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
    )
    if len(ids) < MIN_POINTS_FREE_PP:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    if len(ids) < MIN_POINTS_DISTORTION:
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    # A low residual on clustered clicks can hide a radial fold elsewhere in
    # the image. Such a model has no usable inverse for some visible pixels.
    # Retry with fewer radial terms, using a fresh initial guess each time.
    attempts = dict.fromkeys((flags, flags | cv2.CALIB_FIX_K2,
                             flags | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2))
    for fit_flags in attempts:
        try:
            err, k_mat, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj.reshape(1, -1, 3), img.reshape(1, -1, 2), (w, h),
                k_guess.copy(), None, flags=fit_flags,
            )
        except cv2.error:
            continue
        if radial_model_covers_image(k_mat, dist.reshape(-1), image_size):
            return float(err), k_mat, dist.reshape(-1), rvecs[0], tvecs[0]
    return None


def radial_model_covers_image(k_mat, dist, image_size: tuple[int, int]) -> bool:
    """Can the first monotonic radial branch reach every image corner?

    With zero tangential distortion, rd = r(1+k1*r²+k2*r⁴+k3*r⁶).
    Its first positive stationary radius bounds the invertible central branch.
    A fold outside the observed image is allowed; one before its corners is not.
    This checks coverage, not calibration accuracy or numerical solver stability.
    """
    k = np.asarray(k_mat, dtype=float)
    d = np.asarray(dist, dtype=float).reshape(-1)
    if (k.shape != (3, 3) or len(d) < 5 or not np.isfinite(k).all()
            or not np.isfinite(d).all() or min(k[0, 0], k[1, 1]) <= 0
            or np.any(d[2:4] != 0)):
        return False
    w, h = image_size
    corners = np.array([[0., 0., 1.], [w-1., 0., 1.],
                        [0., h-1., 1.], [w-1., h-1., 1.]])
    try:
        normalized = corners @ np.linalg.inv(k).T
    except np.linalg.LinAlgError:
        return False
    required = float(np.linalg.norm(normalized[:, :2], axis=1).max())
    k1, k2, k3 = d[0], d[1], d[4]
    roots = np.roots([7*k3, 5*k2, 3*k1, 1.])
    positive = [float(v.real) for v in roots if abs(v.imag) < 1e-9 and v.real > 0]
    if not positive:
        return True
    q = min(positive)
    maximum = np.sqrt(q) * (1+k1*q+k2*q*q+k3*q*q*q)
    return bool(np.isfinite(maximum) and maximum > required)


def mirror_labels(spec: CourtSpec, image_points: dict) -> dict:
    """Relabel each keypoint as its half-turn image (x -> W - x, y -> L - y).

    The court is symmetric, so near/far assignment is a pure convention — but
    scoring sides depend on it. If the solved camera lands beyond mid-court,
    the user labeled near/far from the other end; renaming their clicks fixes
    it. The relabel must be the court's 180-degree rotation: swapping near/far
    alone (y -> L - y) is a reflection, and the best pose for a reflected
    court sits with every point behind the camera while still reprojecting
    well — so left/right swap together with near/far."""
    by_xyz = {kp.xyz: kp.id for kp in spec.keypoints.values()}
    out = {}
    for kid, uv in image_points.items():
        x, y, z = spec.keypoints[kid].xyz
        mirrored = by_xyz.get((round(spec.width - x, 6), round(spec.length - y, 6), z), kid)
        out[mirrored] = uv
    return out


def calibrate(
    spec: CourtSpec,
    image_points: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    _allow_flip: bool = True,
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

    # --- Full pose with iterative outlier-click rejection
    points = dict(image_points)
    dropped: list[str] = []
    fit = None
    max_drops = int(len(image_points) * MAX_DROP_FRAC)
    while len(points) >= MIN_POINTS_POSE:
        fit = _calibrate_pose(spec, points, image_size)
        if fit is None:
            break
        _, k_mat, dist, rvec, tvec = fit
        ids = list(points)
        pts3 = np.array([spec.keypoints[k].xyz for k in ids], dtype=np.float64)
        proj, _ = _project_pose(pts3, k_mat, rvec, tvec, dist)
        errs = np.array(
            [np.linalg.norm(proj[i] - np.array(points[k])) for i, k in enumerate(ids)]
        )
        med = float(np.median(errs))
        worst = int(np.argmax(errs))
        # drop clearly inconsistent clicks (mis-clicked / off-screen guesses)
        if (
            len(dropped) < max_drops
            and errs[worst] > max(OUTLIER_FACTOR * med, 15.0)
            and len(points) > MIN_POINTS_POSE
        ):
            dropped.append(ids[worst])
            del points[ids[worst]]
            continue
        break

    k_mat = dist = rvec = tvec = None
    pose_err = None
    if fit is not None:
        pose_err, k_mat, dist, rvec, tvec = fit

    # --- Homography on undistorted coordinates (falls back to raw when no pose)
    ground_kept = [k for k in ground_ids if k not in dropped]
    if len(ground_kept) < MIN_POINTS_HOMOGRAPHY:
        ground_kept = ground_ids
    img_g = np.array([image_points[k] for k in ground_kept], dtype=np.float64)
    court_g = np.array(
        [spec.keypoints[k].xyz[:2] for k in ground_kept], dtype=np.float64
    )
    if k_mat is not None:
        img_g_h = cv2.undistortPoints(
            img_g.reshape(-1, 1, 2), k_mat, dist, P=k_mat
        ).reshape(-1, 2)
    else:
        img_g_h = img_g
    h_ci, _ = cv2.findHomography(img_g_h, court_g)
    if h_ci is None:
        raise ValueError("homography estimation failed (degenerate points?)")
    h_ic = np.linalg.inv(h_ci)

    # --- Per-point residuals over ALL clicked points (incl. dropped, for UI)
    point_errors: dict[str, float] = {}
    all_ids = list(image_points)
    if rvec is not None:
        pts3 = np.array([spec.keypoints[k].xyz for k in all_ids], dtype=np.float64)
        proj, _ = _project_pose(pts3, k_mat, rvec, tvec, dist)
        for i, kid in enumerate(all_ids):
            point_errors[kid] = float(
                np.linalg.norm(proj[i] - np.array(image_points[kid]))
            )
    else:
        proj_g = cv2.perspectiveTransform(
            court_g.reshape(-1, 1, 2), h_ic
        ).reshape(-1, 2)
        for i, kid in enumerate(ground_kept):
            point_errors[kid] = float(
                np.linalg.norm(proj_g[i] - np.array(image_points[kid]))
            )

    # --- Overlay lines for the validation view (distortion-aware, subsampled
    # so curved lines render curved)
    overlay: list[dict] = []
    for a, b in spec.lines:
        elevated = a[2] != 0.0 or b[2] != 0.0
        seg = np.linspace(a, b, 12)
        if rvec is not None:
            proj, in_front = _project_pose(seg, k_mat, rvec, tvec, dist)
            if not in_front.all():
                continue
        elif not elevated:
            ground = seg[:, :2].reshape(-1, 1, 2)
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
        # Normalize convention: the camera side is "near" (y < L/2). A camera
        # solving beyond mid-court means the user's near/far labels were
        # mirrored — rename their clicks and solve once more.
        if _allow_flip and cam_pos[1] > spec.length / 2:
            result = calibrate(
                spec, mirror_labels(spec, image_points), image_size,
                _allow_flip=False,
            )
            result.flipped = True
            return result

    return CalibrationResult(
        h_court_from_image=h_ci.tolist(),
        h_image_from_court=h_ic.tolist(),
        camera_matrix=k_mat.tolist() if k_mat is not None else None,
        dist_coeffs=dist.tolist() if dist is not None else None,
        rvec=rvec.reshape(3).tolist() if rvec is not None else None,
        tvec=tvec.reshape(3).tolist() if tvec is not None else None,
        camera_position=cam_pos,
        pose_reproj_error_px=pose_err,
        point_errors_px=point_errors,
        dropped_points=dropped,
        overlay_lines=overlay,
    )


def pose_is_sane(result: "CalibrationResult", spec: CourtSpec) -> bool:
    """Physically plausible solve: camera behind a baseline at real height.
    Least-squares can reach absurd minima (cameras hundreds of meters out)
    with slightly lower residuals — never prefer those."""
    cam = result.camera_position
    if cam is None:
        return False
    x, y, z = cam
    behind = y < 2.0 or y > spec.length - 2.0
    # Amateur phones on short tripods sit ~1.2-1.5 m up (verified on two
    # 2026-10 venues at 1.39 m and 1.53 m), so the floor is 1.0 m, not 1.5 m.
    return behind and 1.0 < z < 25.0 and -30.0 < x < spec.width + 30.0 and abs(y) < 80.0


def image_to_court(
    h_court_from_image: list[list[float]], points_px: np.ndarray
) -> np.ndarray:
    """Map Nx2 image pixels to court-plane meters via homography only.
    Only correct for distortion-free cameras; prefer CourtMapper."""
    h = np.asarray(h_court_from_image, dtype=np.float64)
    return cv2.perspectiveTransform(
        points_px.astype(np.float64).reshape(-1, 1, 2), h
    ).reshape(-1, 2)


def visible_court_polygon(
    result: dict,
    image_size: tuple[int, int],
    spec: CourtSpec,
    cell: float = 0.1,
) -> list[list[float]] | None:
    """Court-floor region the camera actually sees, as a polygon in meters.

    Grid-samples the floor, projects each cell through the full camera model
    (pose + distortion), keeps cells that land inside the frame and in front
    of the camera, then extracts the largest contour. Used to shade the blind
    zone (e.g. the area under the camera) on the minimap.
    Returns None when the calibration has no camera pose.
    """
    if not result.get("camera_matrix"):
        return None
    k = np.asarray(result["camera_matrix"], dtype=np.float64)
    dist = np.asarray(result.get("dist_coeffs") or [0, 0, 0, 0, 0], dtype=np.float64)
    rvec = np.asarray(result["rvec"], dtype=np.float64)
    tvec = np.asarray(result["tvec"], dtype=np.float64)
    w, h = image_size

    nx, ny = int(spec.width / cell), int(spec.length / cell)
    xs = (np.arange(nx) + 0.5) * cell
    ys = (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    pts3 = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)

    r, _ = cv2.Rodrigues(rvec.reshape(3))
    cam_z = (r @ pts3.T + tvec.reshape(3, 1))[2]
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, k, dist)
    proj = proj.reshape(-1, 2)
    ok = (
        (cam_z > 0.1)
        & (proj[:, 0] >= 0) & (proj[:, 0] < w)
        & (proj[:, 1] >= 0) & (proj[:, 1] < h)
    )
    mask = ok.reshape(ny, nx).astype(np.uint8)
    if mask.sum() == 0:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(largest, 2.0, True).reshape(-1, 2)
    # grid indices -> court meters
    return [[float((px + 0.5) * cell), float((py + 0.5) * cell)] for px, py in approx]


class CourtMapper:
    """Distortion-aware image→court mapping built from a stored calibration
    result dict. Falls back to plain homography when no camera model exists."""

    def __init__(self, result: dict):
        self.h_ci = np.asarray(result["h_court_from_image"], dtype=np.float64)
        self.k = self.dist = None
        if result.get("camera_matrix"):
            self.k = np.asarray(result["camera_matrix"], dtype=np.float64)
            self.dist = np.asarray(
                result.get("dist_coeffs") or [0, 0, 0, 0, 0], dtype=np.float64
            )
            self.rvec = np.asarray(result["rvec"], dtype=np.float64)
            self.tvec = np.asarray(result["tvec"], dtype=np.float64)
        # Homography denominator sign for a known on-court point (1m inside
        # the origin corner). Pixels beyond the horizon flip this sign and
        # would otherwise project back to finite on-court coordinates.
        ref = np.linalg.inv(self.h_ci) @ np.array([1.0, 1.0, 1.0])
        self._ground_sign = 1.0 if ref[2] > 0 else -1.0

    def undistort(self, points_px: np.ndarray) -> np.ndarray:
        pts = points_px.astype(np.float64).reshape(-1, 1, 2)
        if self.k is None:
            return pts.reshape(-1, 2)
        return cv2.undistortPoints(pts, self.k, self.dist, P=self.k).reshape(-1, 2)

    def to_court(self, points_px: np.ndarray) -> np.ndarray:
        """Nx2 raw image pixels -> court-plane meters (ground assumption)."""
        und = self.undistort(points_px).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(und, self.h_ci).reshape(-1, 2)

    def expected_pixel_height(self, court_xy, height_m: float = 1.7
                              ) -> float | None:
        """Pixel height of a standing person at a court position, or None
        when the calibration has no camera pose. Lets callers reject
        detections whose apparent size contradicts their claimed position
        (seated/occluded spectators whose box bottom projects on-court)."""
        if self.k is None:
            return None
        x, y = float(court_xy[0]), float(court_xy[1])
        pts = np.array([[x, y, 0.0], [x, y, height_m]])
        proj, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.k,
                                    self.dist)
        proj = proj.reshape(-1, 2)
        return float(abs(proj[0, 1] - proj[1, 1]))

    def on_ground(self, points_px: np.ndarray) -> np.ndarray:
        """N bool: pixel lies on the ground plane's visible side. False for
        beyond-horizon pixels (elevated spectators, stands, sky), whose
        to_court() result is a sign-flipped mirage inside the court."""
        und = self.undistort(points_px)
        w = und @ self.h_ci[2, :2] + self.h_ci[2, 2]
        return (np.sign(w) == self._ground_sign)


def select_inlier_points(
    spec: CourtSpec,
    points: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    max_drop: int = 2,
    tol_frac: float = 0.012,
) -> tuple[dict[str, tuple[float, float]], CalibrationResult] | None:
    """Robust subset selection over detected court keypoints.

    Auto-calibration on unseen venues can occasionally place 1-2 keypoints on a
    wrong line hundreds of pixels away, corrupting greedy worst-residual
    rejection. Exhaustively tests dropping up to `max_drop` points, scores each
    physically-sane solve by how many original proposals it explains within
    `tol_frac * width`, and re-solves on the winning inlier set.
    """
    from itertools import combinations

    tol = tol_frac * image_size[0]
    ids = sorted(points)
    if len(ids) < MIN_POINTS_POSE:
        return None
    best = None  # ((n_inliers, -mean_err), inlier_ids)
    for drop in range(0, min(max_drop, max(len(ids) - MIN_POINTS_POSE, 0)) + 1):
        for sub in combinations(ids, len(ids) - drop):
            try:
                res = calibrate(spec, {k: points[k] for k in sub}, image_size)
            except ValueError:
                continue
            if res.camera_matrix is None or not pose_is_sane(res, spec):
                continue
            xyz = np.array([spec.keypoints[k].xyz for k in ids], dtype=np.float64)
            proj, _ = cv2.projectPoints(
                xyz, np.array(res.rvec), np.array(res.tvec),
                np.array(res.camera_matrix), np.array(res.dist_coeffs),
            )
            err = np.linalg.norm(
                proj.reshape(-1, 2) - np.array([points[k] for k in ids]), axis=1
            )
            keep = [k for k, e in zip(ids, err) if e <= tol]
            mean_e = float(np.mean([e for e in err if e <= tol])) if keep else float("inf")
            key = (len(keep), -mean_e)
            if best is None or key > best[0]:
                best = (key, keep)
    if best is None or len(best[1]) < MIN_POINTS_POSE:
        return None
    inl = {k: points[k] for k in best[1]}
    try:
        res = calibrate(spec, inl, image_size)
    except ValueError:
        return None
    if res.camera_matrix is None or not pose_is_sane(res, spec):
        return None
    return inl, res

