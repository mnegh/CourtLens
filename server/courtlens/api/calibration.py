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
from courtlens.db import session
from courtlens.db.models import Calibration, Clip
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


@router.post("/clips/{clip_id}/calibration")
def create_calibration(clip_id: str, req: CalibrationRequest) -> dict:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        if not clip.width or not clip.height:
            raise HTTPException(409, "clip not ingested yet")

    spec = get_spec(req.sport)
    try:
        result = calibrate(spec, req.points, (clip.width, clip.height))
    except ValueError as e:
        raise HTTPException(422, str(e))
    # If calibration mirrored near/far to normalize the camera side, store the
    # corrected labels so the UI and result stay consistent.
    points = mirror_labels(spec, req.points) if result.flipped else req.points

    with session() as s:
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

    return {"id": cal.id, "clip_id": clip_id, "sport": req.sport,
            "points": points, **asdict(result),
            "visible_court": visible_court_polygon(
                asdict(result), (clip.width, clip.height), spec)}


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
