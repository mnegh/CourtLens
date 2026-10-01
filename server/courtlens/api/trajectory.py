"""Explicit, optional trajectory comparison; published analysis is unaffected."""
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from sqlmodel import select

from courtlens.api.lifecycle import require_idle
from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.db import session, write_session
from courtlens.db.models import Calibration, Clip, Job

router = APIRouter(prefix="/api/clips", tags=["trajectory"])


@router.post("/{clip_id}/trajectory/comparison", status_code=202)
def compare_trajectory(clip_id: str) -> Job:
    with write_session() as s:
        clip = require_idle(s, clip_id)
        if clip.status != "ready" or clip.analytics_stale or not (clip_dir(clip_id) / "track.json").exists():
            raise HTTPException(409, "run analysis before comparing trajectories")
        cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
        if cal is None or not json.loads(cal.result_json).get("camera_matrix"):
            raise HTTPException(409, "full camera calibration required")
        if not (WEIGHTS_DIR / "trajectory_candidate.pt").exists():
            raise HTTPException(409, "trajectory candidate weights are not installed")
        job = Job(clip_id=clip_id, stage="reconstruct_trajectory")
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


def _artifact(clip_id):
    with session() as s:
        if s.get(Clip, clip_id) is None:
            raise HTTPException(404, "clip not found")
    path = clip_dir(clip_id) / "trajectory_comparison.json"
    if not path.exists():
        raise HTTPException(404, "trajectory comparison has not been generated")
    return path


@router.get("/{clip_id}/trajectory/comparison")
def get_comparison(clip_id: str) -> dict:
    result = json.loads(_artifact(clip_id).read_text())
    return {key: result[key] for key in (
        "mode", "shots", "model_metadata", "model_sha256", "calibration_id"
    )}


@router.get("/{clip_id}/trajectory")
def get_trajectory(clip_id: str) -> FileResponse:
    return FileResponse(_artifact(clip_id), media_type="application/json",
                        filename="trajectory_comparison.json")
