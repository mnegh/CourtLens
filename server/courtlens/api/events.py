import json

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.db import REAL_SOURCES, session, write_session
from courtlens.db.models import Calibration, Clip, Event, Job, Shot
from courtlens.api.lifecycle import require_idle, enqueue_refresh
from courtlens.pipeline.review import REASONS, flag_events

router = APIRouter(prefix="/api", tags=["events"])

EVENT_TYPES = {"hit", "floor_bounce", "wall_bounce"}


def _court_pos(clip_id: str, frame: int) -> tuple[float | None, float | None]:
    """Ball court position at a frame, via track + calibration (if present)."""
    track_f = clip_dir(clip_id) / "track.json"
    if not track_f.exists():
        return None, None
    track = json.loads(track_f.read_text())
    if frame < 0 or frame >= len(track["points"]) or track["points"][frame] is None:
        return None, None
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    if cal is None:
        return None, None
    mapper = CourtMapper(json.loads(cal.result_json))
    pt = mapper.to_court(np.array([track["points"][frame]]))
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
    frame: int = Field(ge=0)
    type: str


def _validate_frame(clip: Clip, frame: int) -> None:
    if clip.frame_count is None:
        raise HTTPException(409, "clip not ingested yet")
    if not 0 <= frame < clip.frame_count:
        raise HTTPException(422, f"frame must be between 0 and {clip.frame_count - 1}")


@router.post("/clips/{clip_id}/events", status_code=201)
def create_event(clip_id: str, req: EventCreate) -> Event:
    if req.type not in EVENT_TYPES:
        raise HTTPException(422, f"type must be one of {sorted(EVENT_TYPES)}")
    with write_session() as s:
        clip = require_idle(s, clip_id)
        _validate_frame(clip, req.frame)
        cx, cy = _court_pos(clip_id, req.frame)
        ev = Event(
            clip_id=clip_id, frame=req.frame, type=req.type,
            confidence=1.0, source="manual", court_x=cx, court_y=cy,
        )
        s.add(ev)
        enqueue_refresh(s, clip)
        s.commit()
        s.refresh(ev)
    return ev


class EventUpdate(BaseModel):
    frame: int | None = Field(default=None, ge=0)
    type: str | None = None


@router.patch("/events/{event_id}")
def update_event(event_id: str, req: EventUpdate) -> Event:
    if req.type is not None and req.type not in EVENT_TYPES:
        raise HTTPException(422, f"type must be one of {sorted(EVENT_TYPES)}")
    with write_session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        clip = require_idle(s, ev.clip_id)
        _validate_frame(clip, req.frame if req.frame is not None else ev.frame)
        changed = (ev.source == "rejected" or
                   (req.frame is not None and req.frame != ev.frame) or
                   (req.type is not None and req.type != ev.type))
        if req.frame is not None:
            ev.frame = req.frame
            ev.court_x, ev.court_y = _court_pos(ev.clip_id, ev.frame)
        if req.type is not None:
            ev.type = req.type
        if changed:
            ev.player = ev.player_id = None
            enqueue_refresh(s, clip)
        ev.source = "manual"  # human-touched: survives re-analysis, trains the classifier
        ev.confidence = 1.0
        s.add(ev)
        s.commit()
        s.refresh(ev)
    return ev


@router.delete("/events/{event_id}", status_code=204)
def delete_event(event_id: str) -> None:
    """Hard delete — for undoing your own manual additions. To tell the
    model an auto event is wrong, reject it instead: that keeps the row as
    a negative training example."""
    with write_session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        clip = require_idle(s, ev.clip_id)
        if ev.source != "rejected":
            enqueue_refresh(s, clip)
        s.delete(ev)
        s.commit()


def _review(event_id: str, source: str) -> Event:
    with write_session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        clip = require_idle(s, ev.clip_id)
        if (ev.source == "rejected") != (source == "rejected"):
            enqueue_refresh(s, clip)
        ev.source = source
        s.add(ev)
        s.commit()
        s.refresh(ev)
    return ev


@router.post("/events/{event_id}/confirm")
def confirm_event(event_id: str) -> Event:
    """This event is real and correctly typed — a positive training row."""
    return _review(event_id, "confirmed")


@router.post("/events/{event_id}/reject")
def reject_event(event_id: str) -> Event:
    """Nothing happened here. The row survives as a negative training
    example and suppresses re-detection at this frame; confirm it to undo."""
    return _review(event_id, "rejected")


@router.get("/clips/{clip_id}/events/review")
def review_queue(clip_id: str) -> dict:
    """Events worth a human decision, by physics rule (pipeline/review.py).

    Only unreviewed (source="auto") rows are queued, so the list shrinks
    as the clip gets labelled.
    """
    track_f = clip_dir(clip_id) / "track.json"
    if not track_f.exists():
        raise HTTPException(409, "analyze the clip first")
    fps = json.loads(track_f.read_text())["fps"]
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        # every row, not clip_events(): rejected rows are labelled work and
        # belong in the progress count even though they are not events
        rows_all = list(s.exec(
            select(Event).where(Event.clip_id == clip_id).order_by(Event.frame)  # type: ignore[attr-defined]
        ))
        serve_frames = [
            r.hit_frame for r in s.exec(
                select(Shot).where(Shot.clip_id == clip_id, Shot.is_serve)
            )
        ]
    spec = get_spec(cal.sport if cal else "padel")
    rows = [
        {"id": e.id, "frame": e.frame, "type": e.type, "source": e.source,
         "court_x": e.court_x, "court_y": e.court_y}
        for e in rows_all if e.source in REAL_SOURCES
    ]
    by_id = {r["id"]: r for r in rows}
    flags = [
        f for f in flag_events(rows, fps, spec, serve_frames)
        if by_id[f["event_id"]]["source"] == "auto"
    ]
    counts: dict[str, int] = {}
    for f in flags:
        counts[f["reason"]] = counts.get(f["reason"], 0) + 1
    return {
        "flags": flags,
        "counts": counts,
        "reasons": REASONS,
        "reviewed": sum(1 for e in rows_all if e.source != "auto"),
        "total": len(rows_all),
    }


@router.get("/clips/{clip_id}/shots")
def list_shots(clip_id: str) -> list[Shot]:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is not None and clip.analytics_stale:
            return []
        return list(
            s.exec(
                select(Shot).where(Shot.clip_id == clip_id).order_by(Shot.hit_frame)
            )
        )


@router.post("/clips/{clip_id}/render", status_code=202)
def rerender(clip_id: str) -> Job:
    """Re-render effects after event edits (no GPU re-inference)."""
    with write_session() as s:
        clip = require_idle(s, clip_id)
        if clip.analytics_stale:
            raise HTTPException(409, "analysis is stale — run analysis first")
        job = Job(clip_id=clip_id, stage="render_fx")
        s.add(job)
        s.commit()
        s.refresh(job)
        return job
