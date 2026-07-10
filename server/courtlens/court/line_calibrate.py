"""Keypoint-free court calibration by line-correspondence fitting.

For fixed cameras mounted roughly behind the court's center axis (the
standard amateur padel recording setup), calibrate WITHOUT any keypoint
detector or LLM:

1. Build a robust white-line mask (median over frames removes players;
   long-segment + colored-neighborhood filters remove lamps, banners and
   cage rails).
2. Detect the dominant line structures: horizontal clusters (service
   lines / net tape) and the central vertical (center service line).
3. Padel paints very few lines and the far service line is often invisible
   through the net mesh, so the structure-to-model-line ASSIGNMENT is
   ambiguous. Enumerate the plausible assignments, fit camera params to
   each by point-to-projected-line least distance, and keep the fit whose
   projected painted lines show real white-paint contrast in the image.

The winning pose proposes ground keypoints for the standard calibrate()
path, so all existing sanity gates still apply downstream.
"""

from __future__ import annotations

import cv2
import numpy as np

from courtlens.court.spec import CourtSpec

# base rotation: court frame (x right, y away, z up) -> camera frame
# (x right, y down, z forward) for a camera looking along +y
_R0 = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def whiteness_mask(img: np.ndarray) -> np.ndarray:
    """Thin-white-line mask: min-channel whiteness (white has ALL channels
    high; colored surfaces have a low channel), then a morphological
    open-subtract so only thin structures survive — big bright regions
    (lamps, banners, walls, sky) would otherwise dominate the fit."""
    mn = img.min(axis=2).astype(np.float32)
    thr = max(120.0, float(mn.mean() + 1.5 * mn.std()))
    mask = (mn >= thr).astype(np.uint8)
    blobs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mask &= ~blobs
    # court lines are painted ON a colored surface: require a saturated
    # neighborhood, which kills white cage rails / banners on gray or dark
    # backgrounds that otherwise decoy the fit
    sat = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
    colored = (sat > 25).astype(np.uint8)
    near_color = cv2.dilate(colored, np.ones((11, 11), np.uint8))
    return mask & near_color


def line_support_mask(frames: list[np.ndarray]) -> np.ndarray:
    """Median of per-frame thin-white masks (static lines survive; players
    and transient glints vanish), then keep only pixels on LONG straight
    segments — court lines are long, cage-mesh highlights are speckle."""
    stack = np.stack([whiteness_mask(f) for f in frames[:9]])
    med = (np.median(stack, axis=0) >= 0.5).astype(np.uint8)
    h, w = med.shape
    segs = cv2.HoughLinesP(med * 255, 1, np.pi / 360, threshold=40,
                           minLineLength=w // 18, maxLineGap=8)
    clean = np.zeros_like(med)
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            cv2.line(clean, (x1, y1), (x2, y2), 1, 3)
    return clean & med


def painted_ground_lines(spec: CourtSpec) -> list:
    """Ground lines that are actually painted white. Tennis paints all of
    them; padel's perimeter is glass/mesh and the under-net ground line is
    bare floor — only the service and center lines carry paint."""
    out = []
    for a, b in spec.lines:
        if a[2] != 0 or b[2] != 0:
            continue
        if spec.wall_planes:  # walled sport: perimeter isn't painted
            if a[0] == b[0] and a[0] in (0.0, spec.width):
                continue
            if a[1] == b[1] and a[1] in (0.0, spec.length):
                continue
            if a[1] == b[1] == spec.length / 2:  # ground under the net
                continue
        out.append((a, b))
    return out


def line_contrast_score(
    img: np.ndarray, spec: CourtSpec, rvec, tvec, k, dist,
    step: float = 0.5, margin: float = 12.0,
) -> tuple[float, int]:
    """Fraction of samples along projected painted lines where the center
    pixel out-brightens both perpendicular neighbors AND the sides are
    court-colored (saturated). The strict evidence test — mesh speckle,
    cage rails, and accidental support don't pass it. `img` is BGR."""
    per = per_line_contrast(img, spec, rvec, tvec, k, dist, step, margin)
    hits = sum(h_ for h_, _ in per)
    samples = sum(n for _, n in per)
    return (hits / samples if samples else 0.0), samples


def per_line_contrast(
    img: np.ndarray, spec: CourtSpec, rvec, tvec, k, dist,
    step: float = 0.5, margin: float = 12.0,
) -> list[tuple[int, int]]:
    """(hits, samples) per painted line — lets callers reason about
    occlusion (e.g. padel's far service line hidden behind the net mesh)
    instead of averaging it away."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(
        img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
    out = []
    for a, b in painted_ground_lines(spec):
        a, b = np.array(a, float), np.array(b, float)
        n = max(int(np.linalg.norm(b - a) / step), 2)
        proj, _ = cv2.projectPoints(np.linspace(a, b, n), rvec, tvec, k, dist)
        proj = proj.reshape(-1, 2)
        hits, samples = 0, 0
        for i in range(len(proj) - 1):
            u, v = proj[i]
            if not (8 <= u < w - 8 and 8 <= v < h - 8):
                continue
            d = proj[i + 1] - proj[i]
            nrm = np.linalg.norm(d)
            if nrm < 1e-3:
                continue
            perp = np.array([-d[1], d[0]]) / nrm
            u1, v1 = int(u + perp[0] * 4), int(v + perp[1] * 4)
            u2, v2 = int(u - perp[0] * 4), int(v - perp[1] * 4)
            samples += 1
            if (gray[int(v), int(u)] - max(gray[v1, u1], gray[v2, u2]) > margin
                    and max(sat[v1, u1], sat[v2, u2]) > 25):
                hits += 1
        out.append((hits, samples))
    return out


def _pose(params):
    """params = (x, y, z, pitch_deg, yaw_deg, roll_deg) -> R, t."""
    x, y, z, pitch, yaw, roll = params
    p, ya, ro = np.deg2rad([pitch, yaw, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    rz = np.array([[np.cos(ro), -np.sin(ro), 0], [np.sin(ro), np.cos(ro), 0], [0, 0, 1]])
    r = rz @ rx @ ry @ _R0
    c = np.array([x, y, z])
    return r, -r @ c


def _project(pts3: np.ndarray, v, w: int, h: int) -> np.ndarray | None:
    """Project Nx3 court points with params v = (pose6, f, k1).
    Returns Nx2 pixels (may fall outside the frame), or None if the
    geometry is degenerate (points behind the camera)."""
    r, t = _pose(v[:6])
    f, k1 = v[6], v[7]
    cam = pts3 @ r.T + t
    if (cam[:, 2] < 0.3).any():
        return None
    xy = cam[:, :2] / cam[:, 2:3]
    if k1:
        xy = xy * (1 + k1 * (xy ** 2).sum(axis=1, keepdims=True))
    return xy * f + np.array([w / 2, h / 2])


def _detect_structures(mask: np.ndarray):
    """Long line structures from the support mask.

    Returns (horiz, vert): horiz = clusters of near-horizontal segments
    sorted bottom-up, each {v, pts}; vert = the dominant central
    near-vertical cluster {x, pts} or None."""
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 360, threshold=45,
                           minLineLength=int(0.07 * w), maxLineGap=14)
    if segs is None:
        return [], None
    horiz, vert = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        n = max(int(np.hypot(x2 - x1, y2 - y1) / 8), 2)
        pts = np.linspace((x1, y1), (x2, y2), n)
        if ang < 25 or ang > 155:
            # v where the segment (extended) crosses the image center column
            if abs(x2 - x1) > 1:
                vc = y1 + (w / 2 - x1) * (y2 - y1) / (x2 - x1)
            else:
                vc = (y1 + y2) / 2
            horiz.append((vc, pts))
        elif 55 < ang < 125:
            vert.append(((x1 + x2) / 2, pts))

    clusters: list[dict] = []
    for vc, pts in sorted(horiz, key=lambda t: t[0]):
        for cl in clusters:
            if abs(cl["v"] - vc) < 0.035 * h:
                cl["pts"].append(pts)
                cl["v"] = (cl["v"] + vc) / 2
                break
        else:
            clusters.append({"v": vc, "pts": [pts]})
    out_h = []
    for cl in clusters:
        pts = np.concatenate(cl["pts"])
        if pts[:, 0].max() - pts[:, 0].min() >= 0.22 * w:
            out_h.append({"v": cl["v"], "pts": pts})
    out_h.sort(key=lambda c: -c["v"])  # bottom-up

    out_v = None
    central = [(x, p) for x, p in vert if 0.25 * w < x < 0.75 * w]
    if central:
        vclusters: list[dict] = []
        for x, pts in sorted(central, key=lambda t: t[0]):
            for cl in vclusters:
                if abs(cl["x"] - x) < 0.03 * w:
                    cl["pts"].append(pts)
                    break
            else:
                vclusters.append({"x": x, "pts": [pts]})
        big = max(vclusters, key=lambda c: sum(len(p) for p in c["pts"]))
        pts = np.concatenate(big["pts"])
        if pts[:, 1].max() - pts[:, 1].min() >= 0.08 * mask.shape[0]:
            out_v = {"x": big["x"], "pts": pts}
    return out_h, out_v


def _model_lines(spec: CourtSpec) -> dict[str, np.ndarray]:
    """Named 3D polylines available for correspondence."""
    w_, l_ = spec.width, spec.length
    near_y, far_y = sorted(
        {a[1] for a, b in painted_ground_lines(spec) if a[1] == b[1]}
    )[:2] if spec.wall_planes else (None, None)
    out = {}
    if spec.wall_planes:
        out["near_service"] = np.linspace((0, near_y, 0), (w_, near_y, 0), 40)
        out["far_service"] = np.linspace((0, far_y, 0), (w_, far_y, 0), 40)
        out["center"] = np.linspace((w_ / 2, near_y, 0), (w_ / 2, far_y, 0), 40)
    xs = np.linspace(0, w_, 40)
    out["net_top"] = np.stack(
        [xs, np.full_like(xs, l_ / 2),
         np.array([spec.net_height_at(x) for x in xs])], axis=1)
    return out


def court_color_mask(img: np.ndarray, below_line_pts: np.ndarray) -> np.ndarray:
    """Segment court-surface-colored pixels. The color model is sampled
    from the band just below the detected near service line — guaranteed
    court carpet for a rear camera."""
    img8 = img.astype(np.uint8)
    hsv = cv2.cvtColor(img8, cv2.COLOR_BGR2HSV).astype(np.int16)
    h_img, w_img = hsv.shape[:2]
    ys, xs = [], []
    for u, v in below_line_pts[:: max(len(below_line_pts) // 40, 1)]:
        for dv in (15, 30, 45):
            if 0 <= v + dv < h_img and 0 <= u < w_img:
                ys.append(int(v + dv)); xs.append(int(u))
    if len(ys) < 10:
        return np.zeros(hsv.shape[:2], np.uint8)
    samp = hsv[ys, xs]
    med = np.median(samp, axis=0)
    dh = np.abs(hsv[:, :, 0] - med[0])
    dh = np.minimum(dh, 180 - dh)  # circular hue
    mask = ((dh < 14)
            & (hsv[:, :, 1] > max(40, med[1] * 0.45))
            & (hsv[:, :, 2] > max(40, med[2] * 0.35))).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _region_grids(spec: CourtSpec):
    """3D sample grids: inside the near half-court, and in strips just
    OUTSIDE the side walls (where court color must stop)."""
    xs = np.arange(0.4, spec.width - 0.39, 0.5)
    ys = np.arange(0.6, spec.length / 2 - 0.59, 0.5)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    sy = np.arange(0.5, spec.length / 2 - 0.49, 0.5)
    strips = []
    for sx in (-0.8, -0.4, spec.width + 0.4, spec.width + 0.8):
        strips.append(np.stack(
            [np.full_like(sy, sx), sy, np.zeros_like(sy)], axis=1))
    return inside, np.concatenate(strips)


def _region_score(v, color_mask, inside_pts, strip_pts, w, h):
    """Court-color coverage inside the near half minus color leakage past
    the side walls. The sidelines' perspective convergence is the strongest
    cue for the depth/focal parameters that painted lines leave soft."""
    proj_in = _project(inside_pts, v, w, h)
    proj_out = _project(strip_pts, v, w, h)
    if proj_in is None or proj_out is None:
        return -1.0
    ok_in = ((proj_in[:, 0] >= 0) & (proj_in[:, 0] < w)
             & (proj_in[:, 1] >= 0) & (proj_in[:, 1] < h))
    if ok_in.sum() < len(inside_pts) * 0.2:
        return -1.0
    vis = proj_in[ok_in].astype(int)
    inside = color_mask[vis[:, 1], vis[:, 0]].mean()
    ok_out = ((proj_out[:, 0] >= 0) & (proj_out[:, 0] < w)
              & (proj_out[:, 1] >= 0) & (proj_out[:, 1] < h))
    leak = 0.0
    if ok_out.sum() >= 8:
        viso = proj_out[ok_out].astype(int)
        leak = color_mask[viso[:, 1], viso[:, 0]].mean()
    return float(inside - leak)


def _corr_cost(v, pairs, point_pairs, w, h, clamp=40.0, pt_weight=8.0):
    """Mean clamped distance from detected structure points to their
    assigned model line's projection, plus strongly-weighted explicit point
    correspondences (line constraints alone are degenerate — poses can
    slide/zoom along the lines)."""
    total, count = 0.0, 0
    for pts3, det in pairs:
        proj = _project(pts3, v, w, h)
        if proj is None:
            return 1e6
        seg_a, seg_b = proj[:-1], proj[1:]
        d = seg_b - seg_a  # M-1 x 2
        det_sub = det[:: max(len(det) // 60, 1)]
        rel = det_sub[:, None, :] - seg_a[None, :, :]  # N x M-1 x 2
        seg_len2 = (d ** 2).sum(axis=1)[None, :]
        tpar = np.clip((rel * d[None, :, :]).sum(axis=2) / (seg_len2 + 1e-9), 0, 1)
        closest = seg_a[None, :, :] + tpar[:, :, None] * d[None, :, :]
        dist = np.linalg.norm(det_sub[:, None, :] - closest, axis=2).min(axis=1)
        total += np.minimum(dist, clamp).sum()
        count += len(det_sub)
    if point_pairs:
        pts3 = np.array([p3 for p3, _ in point_pairs], dtype=float)
        proj = _project(pts3, v, w, h)
        if proj is None:
            return 1e6
        for (_, p2), pr in zip(point_pairs, proj):
            e = min(float(np.linalg.norm(np.array(p2) - pr)), clamp * 2)
            total += pt_weight * e
            count += pt_weight
    return total / max(count, 1)


def fit_court_by_lines(
    frames: list[np.ndarray] | np.ndarray, spec: CourtSpec,
    min_contrast: float = 0.6, max_cost: float = 6.0,
) -> dict | None:
    """Fit a centered-rear-camera pose; return proposed ground keypoints
    {kp_id: (u, v)} for the standard calibrate() path, or None."""
    from scipy.optimize import minimize

    if isinstance(frames, np.ndarray):
        frames = [frames]
    img = frames[len(frames) // 2]
    h, w = img.shape[:2]
    mask = line_support_mask(frames)
    horiz, vert = _detect_structures(mask)
    if len(horiz) < 2 or vert is None:
        return None
    model = _model_lines(spec)
    if "near_service" not in model:
        return None

    # assignment hypotheses: bottom horizontal = near service (a rear camera
    # always sees it lowest); upper horizontals are net tape and/or the far
    # service line — often invisible through the mesh, so enumerate
    hypos = []
    h0 = horiz[0]["pts"]
    uppers = horiz[1:3]
    for hu in uppers:
        hypos.append([("near_service", h0), ("net_top", hu["pts"])])
        hypos.append([("near_service", h0), ("far_service", hu["pts"])])
    if len(uppers) == 2:
        hypos.append([("near_service", h0), ("far_service", uppers[0]["pts"]),
                      ("net_top", uppers[1]["pts"])])

    # explicit point correspondence: the center line's bottom end is the
    # near-T (it meets the near service line). Its top end is NOT usable —
    # the net tape occludes it at a pose-dependent height.
    near_y = float(model["near_service"][0][1])
    point_pairs = []
    vpts = vert["pts"]
    v_bot = vpts[vpts[:, 1].argmax()]
    if abs(v_bot[1] - horiz[0]["v"]) < 0.05 * h:
        point_pairs.append(((spec.width / 2, near_y, 0.0), tuple(v_bot)))

    cx = spec.width / 2
    med_img = np.median(
        np.stack([f.astype(np.float32) for f in frames[:9]]), axis=0)

    # court-surface color region: the sideline boundaries carry the
    # perspective cues the sparse painted lines don't
    color_mask = court_color_mask(med_img, h0)
    inside_pts, strip_pts = _region_grids(spec)

    def contrast_of(v):
        """Occlusion-aware acceptance: score = mean of the two BEST painted
        lines (the far service line is legitimately invisible through the
        net mesh in many venues); a fit is real when at least two distinct
        painted lines independently show paint under it."""
        r, t = _pose(v[:6])
        rvec, _ = cv2.Rodrigues(r)
        k = np.array([[v[6], 0, w / 2], [0, v[6], h / 2], [0, 0, 1.0]])
        per = per_line_contrast(
            med_img, spec, rvec, t, k, np.array([v[7], 0, 0, 0, 0]))
        scores = sorted(
            (h_ / n for h_, n in per if n >= 10), reverse=True)
        n_total = sum(n for _, n in per)
        if len(scores) < 2:
            return 0.0, n_total
        return (scores[0] + scores[1]) / 2, n_total

    lo = np.array([cx - 3, -12.0, 1.2, 3, -25, -10, 0.3 * w, -0.35])
    hi = np.array([cx + 3, -0.2, 15.0, 60, 25, 10, 2.2 * w, 0.35])
    REGION_W = 30.0  # px-equivalent weight of the color-region term

    best = None  # (contrast, cost, params)
    for hypo in hypos:
        pairs = [(model[name], det) for name, det in hypo]
        pairs.append((model["center"], vert["pts"]))

        def cost(v):
            c = _corr_cost(v, pairs, point_pairs, w, h)
            if c >= 1e6:
                return c
            reg = _region_score(v, color_mask, inside_pts, strip_pts, w, h)
            return c + REGION_W * (1.0 - reg)

        def neg(v):
            if np.any(v < lo) or np.any(v > hi):
                return 1e6
            return cost(v)

        # coarse grid on the center axis, then refine the best seeds
        seeds = []
        for y in np.arange(-7.0, 0.01, 1.0):
            for z in np.arange(1.4, 8.1, 0.8):
                for pitch in np.arange(6, 46, 5):
                    for f in np.linspace(0.45 * w, 1.8 * w, 6):
                        c = cost(np.array([cx, y, z, pitch, 0, 0, f, 0.0]))
                        seeds.append((c, (cx, y, z, pitch, 0.0, 0.0, f, 0.0)))
        seeds.sort(key=lambda t: t[0])
        for _, p0 in seeds[:6]:
            res = minimize(neg, np.array(p0), method="Nelder-Mead",
                           options={"maxiter": 800, "xatol": 1e-3,
                                    "fatol": 1e-4})
            if _corr_cost(res.x, pairs, point_pairs, w, h) > max_cost:
                continue
            c, n = contrast_of(res.x)
            if n < 40:
                continue
            if best is None or c > best[0]:
                best = (c, res.fun, res.x)
    if best is None or best[0] < min_contrast:
        return None
    _, _, best_p = best

    out = {}
    ids = [kid for kid, kp in spec.keypoints.items() if kp.xyz[2] == 0.0]
    pts3 = np.array([spec.keypoints[i].xyz for i in ids], dtype=float)
    proj = _project(pts3, best_p, w, h)
    if proj is None:
        return None
    for kid, (u, v) in zip(ids, proj):
        if 0 <= u < w and 0 <= v < h:
            out[kid] = (round(float(u), 2), round(float(v), 2))
    return out if len(out) >= 6 else None
