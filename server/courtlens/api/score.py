from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlmodel import select

from courtlens.db import session, write_session
from courtlens.db.models import Clip, Job, Rally
from courtlens.config import clip_dir
from courtlens.api.lifecycle import require_idle, invalidate_exports
from courtlens.pipeline.scoring import SIDES, score_timeline

router = APIRouter(prefix="/api", tags=["score"])


@router.get("/clips/{clip_id}/rallies")
def list_rallies(clip_id: str) -> list[Rally]:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is not None and clip.analytics_stale:
            return []
        return list(
            s.exec(
                select(Rally).where(Rally.clip_id == clip_id).order_by(Rally.index)
            )
        )


class RallyUpdate(BaseModel):
    winner: str | None = None  # near | far | None to unscore


@router.patch("/rallies/{rally_id}")
def update_rally(rally_id: str, req: RallyUpdate) -> Rally:
    if req.winner is not None and req.winner not in SIDES:
        raise HTTPException(422, f"winner must be one of {SIDES} or null")
    with write_session() as s:
        rally = s.get(Rally, rally_id)
        if rally is None:
            raise HTTPException(404, "rally not found")
        clip = require_idle(s, rally.clip_id)
        if clip.analytics_stale:
            raise HTTPException(409, "analysis is stale — run analysis first")
        invalidate_exports(clip.id)
        if (clip_dir(clip.id) / "track.json").exists():
            s.add(Job(clip_id=clip.id, stage="render_fx"))
        rally.winner = req.winner
        rally.winner_source = "manual"
        s.add(rally)
        s.commit()
        s.refresh(rally)
        return rally


@router.get("/clips/{clip_id}/score")
def get_score(clip_id: str) -> dict:
    """Score timeline derived from rally winners (event-sourced: edits to any
    rally winner recompute everything downstream)."""
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise HTTPException(404, "clip not found")
        rallies = list(
            s.exec(
                select(Rally).where(Rally.clip_id == clip_id).order_by(Rally.index)
            )
        )
    if clip.analytics_stale:
        rallies = []
    timeline = score_timeline(
        [r.winner for r in rallies], golden_point=clip.golden_point, best_of=clip.best_of
    )
    return {
        "golden_point": clip.golden_point,
        "best_of": clip.best_of,
        "stale": clip.analytics_stale,
        "rallies": [
            {
                "id": r.id,
                "index": r.index,
                "start_frame": r.start_frame,
                "end_frame": r.end_frame,
                "winner": r.winner,
                "winner_source": r.winner_source,
                "score_after": timeline[i] if i < len(timeline) else None,
            }
            for i, r in enumerate(rallies)
        ],
        "final": timeline[-1] if timeline else None,
    }


class ScoreSettings(BaseModel):
    golden_point: bool
    best_of: Literal[3, 5]


@router.patch("/clips/{clip_id}/score/settings")
def update_settings(clip_id: str, req: ScoreSettings) -> dict:
    with write_session() as s:
        clip = require_idle(s, clip_id)
        clip.golden_point = req.golden_point
        clip.best_of = req.best_of
        s.add(clip)
        invalidate_exports(clip_id)
        if not clip.analytics_stale and (clip_dir(clip_id) / "track.json").exists():
            s.add(Job(clip_id=clip_id, stage="render_fx"))
        s.commit()
    return get_score(clip_id)
