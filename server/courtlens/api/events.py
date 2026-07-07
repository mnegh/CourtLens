import json

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import image_to_court
from courtlens.db import session
from courtlens.db.models import Calibration, Event, Job, Shot
from courtlens.pipeline.speed import compute_shots

router = APIRouter(prefix="/api", tags=["events"])

EVENT_TYPES = {"hit", "floor_bounce", "wall_bounce"}


def _court_pos(clip_id: str, frame: int) -> tuple[float | None, float | None]:
    """Ball court position at a frame, via track + calibration (if present)."""
    track_f = clip_dir(clip_id) / "track.json"
    if not track_f.exists():
        return None, None
    track = json.loads(track_f.read_text())
    if frame >= len(track["points"]) or track["points"][frame] is None:
        return None, None
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    if cal is None:
        return None, None
    h_ci = json.loads(cal.result_json)["h_court_from_image"]
    pt = image_to_court(h_ci, np.array([track["points"][frame]]))
    return float(pt[0, 0]), float(pt[0, 1])


@router.get("/clips/{clip_id}/events")
def list_events(clip_id: str) -> list[Event]:
    with session() as s:
        return list(
            s.exec(
                select(Event).where(Event.clip_id == clip_id).order_by(Event.frame)
            )
        )


class EventCreate(BaseModel):
    frame: int
    type: str


@router.post("/clips/{clip_id}/events", status_code=201)
def create_event(clip_id: str, req: EventCreate) -> Event:
    if req.type not in EVENT_TYPES:
        raise HTTPException(422, f"type must be one of {sorted(EVENT_TYPES)}")
    cx, cy = _court_pos(clip_id, req.frame)
    with session() as s:
        ev = Event(
            clip_id=clip_id, frame=req.frame, type=req.type,
            confidence=1.0, source="manual", court_x=cx, court_y=cy,
        )
        s.add(ev)
        s.commit()
        s.refresh(ev)
    compute_shots(clip_id)
    return ev


class EventUpdate(BaseModel):
    frame: int | None = None
    type: str | None = None


@router.patch("/events/{event_id}")
def update_event(event_id: str, req: EventUpdate) -> Event:
    if req.type is not None and req.type not in EVENT_TYPES:
        raise HTTPException(422, f"type must be one of {sorted(EVENT_TYPES)}")
    with session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        if req.frame is not None:
            ev.frame = req.frame
            ev.court_x, ev.court_y = _court_pos(ev.clip_id, ev.frame)
        if req.type is not None:
            ev.type = req.type
        ev.source = "manual"  # human-touched: survives re-analysis, trains the classifier
        ev.confidence = 1.0
        s.add(ev)
        s.commit()
        s.refresh(ev)
        clip_id = ev.clip_id
    compute_shots(clip_id)
    return ev


@router.delete("/events/{event_id}", status_code=204)
def delete_event(event_id: str) -> None:
    with session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        clip_id = ev.clip_id
        s.delete(ev)
        s.commit()
    compute_shots(clip_id)


@router.get("/clips/{clip_id}/shots")
def list_shots(clip_id: str) -> list[Shot]:
    with session() as s:
        return list(
            s.exec(
                select(Shot).where(Shot.clip_id == clip_id).order_by(Shot.hit_frame)
            )
        )


@router.post("/clips/{clip_id}/render", status_code=202)
def rerender(clip_id: str) -> Job:
    """Re-render effects after event edits (no GPU re-inference)."""
    with session() as s:
        active = s.exec(
            select(Job).where(
                Job.clip_id == clip_id,
                Job.status.in_(("pending", "running")),  # type: ignore[attr-defined]
            )
        ).first()
        if active:
            raise HTTPException(409, f"job {active.stage} already {active.status}")
        job = Job(clip_id=clip_id, stage="render_fx")
        s.add(job)
        s.commit()
        s.refresh(job)
        return job
