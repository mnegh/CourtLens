"""Shared mutation guards and invalidation of derived analysis."""

import shutil

from fastapi import HTTPException
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db.models import Clip, Event, Job, Shot

ACTIVE_STATUSES = ("pending", "running", "cancelling")


def require_idle(s, clip_id: str) -> Clip:
    """Call inside write_session so a worker cannot claim between checks."""
    clip = s.get(Clip, clip_id)
    if clip is None:
        raise HTTPException(404, "clip not found")
    active = s.exec(select(Job).where(
        Job.clip_id == clip_id, Job.status.in_(ACTIVE_STATUSES)
    )).first()
    if active:
        raise HTTPException(409, f"job {active.stage} already {active.status}")
    return clip


def invalidate_exports(clip_id: str) -> None:
    cdir = clip_dir(clip_id)
    (cdir / "render_fx.mp4").unlink(missing_ok=True)
    shutil.rmtree(cdir / "highlights", ignore_errors=True)


def invalidate_analysis(s, clip: Clip, *, geometry: bool = False) -> None:
    """Keep reviewed events and rally decisions, hide obsolete derived data."""
    clip.analytics_stale = True
    s.add(clip)
    for shot in s.exec(select(Shot).where(Shot.clip_id == clip.id)):
        s.delete(shot)
    invalidate_exports(clip.id)
    (clip_dir(clip.id) / "trajectory_comparison.json").unlink(missing_ok=True)
    (clip_dir(clip.id) / "event_context.json").unlink(missing_ok=True)
    (clip_dir(clip.id) / "service_speed_context.json").unlink(missing_ok=True)
    if geometry:
        for ev in s.exec(select(Event).where(Event.clip_id == clip.id)):
            ev.court_x = ev.court_y = None
            ev.player = ev.player_id = None
            s.add(ev)
        cdir = clip_dir(clip.id)
        for name in ("players.json", "track.json", "render_trail.mp4"):
            (cdir / name).unlink(missing_ok=True)
        for path in cdir.glob("heatmap*.png"):
            path.unlink()


def enqueue_refresh(s, clip: Clip) -> None:
    invalidate_analysis(s, clip)
    if (clip_dir(clip.id) / "track.json").exists():
        s.add(Job(clip_id=clip.id, stage="refresh_shots"))
