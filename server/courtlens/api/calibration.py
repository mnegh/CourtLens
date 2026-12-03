import json
import subprocess
from dataclasses import asdict

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import calibrate, mirror_labels, visible_court_polygon
from courtlens.court.spec import get_spec
from courtlens.db import session, write_session
from courtlens.db.models import Calibration, Clip, Job
from courtlens.api.lifecycle import require_idle, invalidate_analysis
from courtlens.pipeline.ingest import _tool

router = APIRouter(prefix="/api", tags=["calibration"])


@router.get("/court/{sport}")
def court_spec(sport: str) -> dict:
    try:
        spec = get_spec(sport)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return {
        "sport": spec.sport,
        "width": spec.width,
        "length": spec.length,
        "keypoints": [
            {"id": kp.id, "label": kp.label, "xyz": kp.xyz, "priority": kp.priority}
            for kp in sorted(spec.keypoints.values(), key=lambda k: (k.priority, k.id))
        ],
        "lines": spec.lines,
        "wall_planes": [asdict(w) for w in spec.wall_planes],
    }


@router.get("/clips/{clip_id}/frame")
def get_frame(clip_id: str, t: float = 0.0) -> FileResponse:
    """Extract (and cache) a single frame as JPEG for the calibration canvas."""
    cdir = clip_dir(clip_id)
    video = cdir / "video.mp4"
    if not video.exists():
        raise HTTPException(404, "video not ready")
    frame = cdir / f"frame_{t:.2f}.jpg"
    if not frame.exists():
        proc = subprocess.run(
            [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
             "-ss", str(t), "-i", str(video), "-frames:v", "1", "-q:v", "2",
             str(frame)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not frame.exists():
            raise HTTPException(500, f"frame extraction failed: {proc.stderr[-500:]}")
    return FileResponse(frame, media_type="image/jpeg")


class CalibrationRequest(BaseModel):
    sport: str = "padel"
    # keypoint id -> [u, v] pixel coords in the *original* video resolution
    points: dict[str, tuple[float, float]]
    # snap clicks to detected white-line intersections and iterate
    # predict -> snap -> recalibrate until convergence
    refine: bool = False
    # video time (seconds) of the frame the user clicked on — clips that
    # open with a splash/intro screen are calibrated from a later frame
    frame_t: float = 0.0


SNAP_RADIUS_M = 0.35  # court meters a snap may search around the prediction
SNAP_MIN_ROI_PX = 6  # smaller windows can't resolve a line intersection


def _refine_points(
    spec, points: dict, frame_path, image_size, iterations: int = 3
) -> dict:
    import cv2
    import numpy as np

    from courtlens.court.refine import snap_to_line_intersection

    img = cv2.imread(str(frame_path))
    if img is None:
        return points
    # Refine only keypoints that were actually provided — inventing new ones
    # from reprojections lets spurious snaps (e.g. at net-post bases) pollute
    # the solve.
    line_keys = [
        k for k in points if spec.keypoints[k].xyz[2] == 0.0
    ]
    current = dict(points)
    for it in range(iterations):
        try:
            res = calibrate(spec, current, image_size)
        except ValueError:
            return points
        if not res.camera_matrix:
            break
        k = np.array(res.camera_matrix)
        dist = np.array(res.dist_coeffs)
        rv, tv = np.array(res.rvec), np.array(res.tvec)
        roi_base = 40 if it == 0 else 22
        snapped = {}
        n_snapped = 0
        for kid in line_keys:
            xyz = np.array([spec.keypoints[kid].xyz], dtype=np.float64)
            proj, _ = cv2.projectPoints(xyz, rv, tv, k, dist)
            u, v = proj.reshape(2)
            if not (0 <= u < image_size[0] and 0 <= v < image_size[1]):
                continue
            # Metric snap radius: never search farther than SNAP_RADIUS_M of
            # court around the prediction. A fixed pixel window spans a
            # meter+ at the compressed far end of a low mount, where it
            # latches onto the net tape / neighboring lines and drags the
            # far service line upward (reported on the c170 clip). Too
            # compressed to search reliably -> keep the user's click as-is.
            probe = xyz + np.array([[0.25, 0.25, 0.0]])
            pproj, _ = cv2.projectPoints(probe, rv, tv, k, dist)
            px_per_m = float(
                np.linalg.norm(pproj.reshape(2) - (u, v))
            ) / float(np.hypot(0.25, 0.25))
            roi_k = int(min(roi_base, SNAP_RADIUS_M * px_per_m))
            if roi_k < SNAP_MIN_ROI_PX:
                if kid in current:
                    snapped[kid] = current[kid]
                continue
            s = snap_to_line_intersection(img, (u, v), roi=roi_k)
            if s:
                snapped[kid] = (round(s[0], 2), round(s[1], 2))
                n_snapped += 1
            elif kid in current:
                # no clean intersection found — keep the click rather than
                # dropping the point (losing a far corner from the solve is
                # far worse than an unrefined one)
                snapped[kid] = current[kid]
        # keep user-supplied non-line points (net posts etc.) as-is
        for kid, p in points.items():
            if kid not in line_keys:
                snapped.setdefault(kid, p)
        if n_snapped < 4:
            return current  # too few snaps to trust; keep last good set
        current = snapped
    return current


@router.post("/clips/{clip_id}/calibration")
def create_calibration(clip_id: str, req: CalibrationRequest) -> dict:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        if not clip.width or not clip.height:
            raise HTTPException(409, "clip not ingested yet")

    spec = get_spec(req.sport)
    points_in = req.points
    if req.refine:
        frame = clip_dir(clip_id) / f"frame_{req.frame_t:.2f}.jpg"
        if not frame.exists():
            get_frame(clip_id, req.frame_t)  # extract via the endpoint logic
        points_in = _refine_points(
            spec, req.points, frame, (clip.width, clip.height)
        )
    try:
        result = calibrate(spec, points_in, (clip.width, clip.height))
    except ValueError as e:
        raise HTTPException(422, str(e))
    req = CalibrationRequest(sport=req.sport, points=points_in)
    # If calibration mirrored near/far to normalize the camera side, store the
    # corrected labels so the UI and result stay consistent.
    points = mirror_labels(spec, req.points) if result.flipped else req.points

    with write_session() as s:
        clip = require_idle(s, clip_id)
        cdir = clip_dir(clip_id)
        had_analysis = (cdir / "ball_raw.json").exists() or (cdir / "track.json").exists()
        if had_analysis:
            invalidate_analysis(s, clip, geometry=True)
            stage = "detect_players" if (cdir / "ball_raw.json").exists() else "detect_ball"
            s.add(Job(clip_id=clip_id, stage=stage))
        # One active calibration per clip: replace any previous one.
        for old in s.exec(select(Calibration).where(Calibration.clip_id == clip_id)):
            s.delete(old)
        cal = Calibration(
            clip_id=clip_id,
            sport=req.sport,
            points_json=json.dumps(points),
            result_json=json.dumps(asdict(result)),
        )
        s.add(cal)
        s.commit()
        s.refresh(cal)
        s.refresh(clip)

    return {"id": cal.id, "clip_id": clip_id, "sport": req.sport,
            "points": points, **asdict(result),
            "visible_court": visible_court_polygon(
                asdict(result), (clip.width, clip.height), spec)}


@router.post("/clips/{clip_id}/calibration/auto")
def auto_calibration(clip_id: str, sport: str = "tennis", t: float = 0.0) -> dict:
    """Zero-click calibration: ensemble of court keypoint detectors propose
    points; each proposal (raw and snap-refined) is calibrated and the best
    physically-sane solve wins. t: base-frame time in seconds (clips that
    open with a splash screen calibrate from a later frame)."""
    import cv2

    from courtlens.court.calibrate import pose_is_sane, select_inlier_points
    from courtlens.models_ml.court_keypoints import CourtKeypointDetector

    frame = clip_dir(clip_id) / f"frame_{t:.2f}.jpg"
    if not frame.exists():
        get_frame(clip_id, t)
    img = cv2.imread(str(frame))
    if img is None:
        raise HTTPException(409, "clip not ingested yet")

    # Multi-frame sampling: players occlude lines in single frames
    frames = [img]
    cap = cv2.VideoCapture(str(clip_dir(clip_id) / "video.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for t in (0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * t))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()

    proposals = []
    try:
        from courtlens.models_ml.court_hrnet import CourtHRNet

        if CourtHRNet.available():
            proposals.append(CourtHRNet().detect_multi(frames, sport))
    except Exception:
        pass
    if sport == "tennis" and CourtKeypointDetector.available():
        proposals.append(CourtKeypointDetector().detect_multi(frames))
    proposals = [p for p in proposals if len(p) >= 6]
    if not proposals:
        raise HTTPException(
            422, "no detector produced enough keypoints — calibrate manually"
        )

    with session() as s:
        clip = s.get(Clip, clip_id)
    spec = get_spec(sport)
    candidates = []
    size = (clip.width, clip.height)
    for p in proposals:
        sel = select_inlier_points(spec, p, size)
        if sel is not None:
            inl, _ = sel
            candidates.append(inl)
            candidates.append(_refine_points(spec, inl, frame, size))
        candidates.append(p)
        candidates.append(_refine_points(spec, p, frame, size))
    best_points, best_key = None, None
    for cand in candidates:
        try:
            res = calibrate(spec, cand, size)
        except ValueError:
            continue
        if not pose_is_sane(res, spec):
            continue
        err = res.pose_reproj_error_px or 1e9
        n_used = len(cand) - len(res.dropped_points)
        # Prefer sane solves with low error (tie-break toward more inlier points)
        key = (-err, n_used)
        if best_key is None or key > best_key:
            best_points, best_key = cand, key
    if best_points is None:
        raise HTTPException(422, "auto-calibration failed — calibrate manually")
    return create_calibration(
        clip_id, CalibrationRequest(sport=sport, points=best_points, refine=False)
    )


@router.get("/calibrations")
def list_calibrations() -> list[dict]:
    """Calibrated clips, newest first — copy sources for a fixed camera
    mount (same venue, same phone position across sessions)."""
    with session() as s:
        cals = list(s.exec(select(Calibration)))
        out = []
        for cal in cals:
            clip = s.get(Clip, cal.clip_id)
            if clip is None:
                continue
            res = json.loads(cal.result_json)
            out.append({
                "clip_id": cal.clip_id,
                "name": clip.original_name,
                "sport": cal.sport,
                "created_at": str(cal.created_at),
                "width": clip.width,
                "height": clip.height,
                "has_pose": bool(res.get("camera_matrix")),
            })
    out.sort(key=lambda c: c["created_at"], reverse=True)
    return out


class CopyCalibrationRequest(BaseModel):
    from_clip_id: str
    # snap the copied points to this clip's line intersections — absorbs
    # small mount shifts between sessions
    refine: bool = True


@router.post("/clips/{clip_id}/calibration/copy")
def copy_calibration(clip_id: str, req: CopyCalibrationRequest) -> dict:
    """Reuse another clip's calibration (fixed-camera venue assumption).

    Copies the source clip's clicked points (scaled if the resolutions
    differ), then recalibrates on THIS clip — with snap-refine by default,
    so a slightly nudged mount still converges onto the real lines.
    """
    with session() as s:
        src = s.exec(
            select(Calibration).where(Calibration.clip_id == req.from_clip_id)
        ).first()
        if src is None:
            raise HTTPException(404, "source clip has no calibration")
        src_clip = s.get(Clip, req.from_clip_id)
        dst_clip = s.get(Clip, clip_id)
        if dst_clip is None:
            raise HTTPException(404, "clip not found")
        if not dst_clip.width or not dst_clip.height:
            raise HTTPException(409, "clip not ingested yet")
    sx = dst_clip.width / (src_clip.width or dst_clip.width)
    sy = dst_clip.height / (src_clip.height or dst_clip.height)
    points = {
        kid: (round(u * sx, 2), round(v * sy, 2))
        for kid, (u, v) in json.loads(src.points_json).items()
    }
    return create_calibration(
        clip_id,
        CalibrationRequest(sport=src.sport, points=points, refine=req.refine),
    )


@router.get("/clips/{clip_id}/calibration")
def get_calibration(clip_id: str) -> dict:
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        if cal is None:
            raise HTTPException(404, "no calibration for this clip")
        clip = s.get(Clip, cal.clip_id)
        res = json.loads(cal.result_json)
        return {"id": cal.id, "clip_id": clip_id, "sport": cal.sport,
                "points": json.loads(cal.points_json),
                **res,
                "visible_court": visible_court_polygon(
                    res, (clip.width, clip.height), get_spec(cal.sport))}
