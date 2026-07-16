import json
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import session
from courtlens.db.models import Clip, Job, Rally

router = APIRouter(prefix="/api/clips", tags=["clips"])

ALLOWED_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


@router.get("")
def list_clips() -> list[Clip]:
    with session() as s:
        return list(s.exec(select(Clip).order_by(Clip.created_at.desc())))


@router.get("/{clip_id}")
def get_clip(clip_id: str) -> Clip:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        return clip


@router.post("", status_code=201)
def upload_clip(file: UploadFile) -> Clip:
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"unsupported file type {suffix}")

    clip = Clip(original_name=file.filename or "clip.mp4")
    cdir = clip_dir(clip.id)
    cdir.mkdir(parents=True, exist_ok=True)
    with open(cdir / f"raw{suffix}", "wb") as out:
        shutil.copyfileobj(file.file, out)

    with session() as s:
        clip.status = "ingesting"
        s.add(clip)
        s.add(Job(clip_id=clip.id, stage="ingest"))
        s.commit()
        s.refresh(clip)
    return clip


@router.get("/{clip_id}/video")
def get_video(clip_id: str) -> FileResponse:
    path = clip_dir(clip_id) / "video.mp4"
    if not path.exists():
        raise HTTPException(404, "video not ready")
    return FileResponse(path, media_type="video/mp4")


@router.post("/{clip_id}/analyze", status_code=202)
def analyze_clip(clip_id: str) -> Job:
    """Kick off the analysis chain: detect_ball -> build_track -> render_trail."""
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        if clip.status != "ready":
            raise HTTPException(409, f"clip is {clip.status}, not ready")
        active = s.exec(
            select(Job).where(
                Job.clip_id == clip_id,
                Job.status.in_(("pending", "running")),  # type: ignore[attr-defined]
            )
        ).first()
        if active:
            raise HTTPException(409, f"job {active.stage} already {active.status}")
        job = Job(clip_id=clip_id, stage="detect_ball")
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


@router.get("/{clip_id}/track")
def get_track(clip_id: str) -> dict:
    """Raw + smoothed ball track for the debug scrubber."""
    cdir = clip_dir(clip_id)
    track_f, raw_f = cdir / "track.json", cdir / "ball_raw.json"
    if not track_f.exists():
        raise HTTPException(404, "track not built yet")
    track = json.loads(track_f.read_text())
    raw = json.loads(raw_f.read_text()) if raw_f.exists() else {}
    track["raw_detections"] = raw.get("detections", [])
    return track


@router.get("/{clip_id}/render/trail")
def get_trail_video(clip_id: str) -> FileResponse:
    path = clip_dir(clip_id) / "render_trail.mp4"
    if not path.exists():
        raise HTTPException(404, "trail render not ready")
    return FileResponse(path, media_type="video/mp4")


@router.get("/{clip_id}/render/fx")
def get_fx_video(clip_id: str) -> FileResponse:
    path = clip_dir(clip_id) / "render_fx.mp4"
    if not path.exists():
        raise HTTPException(404, "fx render not ready")
    return FileResponse(path, media_type="video/mp4")


PLAYER_IDS = ("near_a", "near_b", "far_a", "far_b")


@router.get("/{clip_id}/heatmap")
def get_heatmap(clip_id: str, player: str | None = None) -> FileResponse:
    """Combined footwork heatmap, or one player's with ?player=near_a."""
    if player is not None and player not in PLAYER_IDS:
        raise HTTPException(422, f"player must be one of {PLAYER_IDS}")
    name = f"heatmap_{player}.png" if player else "heatmap.png"
    path = clip_dir(clip_id) / name
    if not path.exists():
        raise HTTPException(404, "heatmap not ready (run detect_players)")
    return FileResponse(path, media_type="image/png")


@router.get("/{clip_id}/players")
def get_players(clip_id: str) -> dict:
    """Strided player court positions + identity for the live minimap
    (boxes and keypoints stripped — the full artifact is megabytes)."""
    path = clip_dir(clip_id) / "players.json"
    if not path.exists():
        raise HTTPException(404, "players not detected yet")
    art = json.loads(path.read_text())
    return {
        "stride": art["stride"],
        "fps": art["fps"],
        "frames": {
            fid: [
                {"xy": p["feet_court"], "pid": p.get("pid")}
                for p in persons
            ]
            for fid, persons in art["frames"].items()
        },
    }


HIGHLIGHT_FILE_RE = re.compile(r"^(rally_\d+|montage)\.mp4$")


@router.post("/{clip_id}/highlights", status_code=202)
def build_highlights(clip_id: str) -> Job:
    """Enqueue per-rally highlight cuts + montage (export_highlights)."""
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        if not s.exec(select(Rally).where(Rally.clip_id == clip_id)).first():
            raise HTTPException(409, "no rallies yet — run analysis first")
        active = s.exec(
            select(Job).where(
                Job.clip_id == clip_id,
                Job.status.in_(("pending", "running")),  # type: ignore[attr-defined]
            )
        ).first()
        if active:
            raise HTTPException(409, f"job {active.stage} already {active.status}")
        job = Job(clip_id=clip_id, stage="export_highlights")
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


@router.get("/{clip_id}/highlights")
def list_highlights(clip_id: str) -> dict:
    """Manifest of exported highlight files (404 until exported)."""
    path = clip_dir(clip_id) / "highlights" / "manifest.json"
    if not path.exists():
        raise HTTPException(404, "highlights not exported yet")
    return json.loads(path.read_text())


@router.get("/{clip_id}/highlights/{name}")
def get_highlight(clip_id: str, name: str) -> FileResponse:
    if not HIGHLIGHT_FILE_RE.match(name):
        raise HTTPException(422, "invalid highlight name")
    path = clip_dir(clip_id) / "highlights" / name
    if not path.exists():
        raise HTTPException(404, "highlight not found")
    return FileResponse(path, media_type="video/mp4", filename=name)


@router.post("/{clip_id}/jobs/cancel")
def cancel_jobs(clip_id: str) -> dict:
    """Cancel the clip's pending and running jobs. Pending jobs die
    immediately; a running job aborts at its next progress checkpoint."""
    with session() as s:
        jobs = list(
            s.exec(
                select(Job).where(
                    Job.clip_id == clip_id,
                    Job.status.in_(("pending", "running")),  # type: ignore[attr-defined]
                )
            )
        )
        was_running = any(j.status == "running" for j in jobs)
        for job in jobs:
            job.status = "cancelled"
            s.add(job)
        clip = s.get(Clip, clip_id)
        if clip is not None and not was_running:
            # nothing running: the worker won't touch the clip, restore it now
            clip.status = "ready"
            s.add(clip)
        s.commit()
        return {"cancelled": len(jobs)}


@router.get("/{clip_id}/jobs")
def clip_jobs(clip_id: str) -> list[Job]:
    with session() as s:
        return list(
            s.exec(
                select(Job).where(Job.clip_id == clip_id).order_by(Job.created_at)
            )
        )


@router.delete("/{clip_id}", status_code=204)
def delete_clip(clip_id: str) -> None:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        for job in s.exec(select(Job).where(Job.clip_id == clip_id)):
            s.delete(job)
        s.delete(clip)
        s.commit()
    shutil.rmtree(clip_dir(clip_id), ignore_errors=True)
