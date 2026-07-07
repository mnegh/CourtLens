from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlmodel import select

from courtlens.db import session
from courtlens.db.models import Rally
from courtlens.pipeline.scoring import SIDES, score_timeline

router = APIRouter(prefix="/api", tags=["score"])


@router.get("/clips/{clip_id}/rallies")
def list_rallies(clip_id: str) -> list[Rally]:
    with session() as s:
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
    with session() as s:
        rally = s.get(Rally, rally_id)
        if rally is None:
            raise HTTPException(404, "rally not found")
        rally.winner = req.winner
        rally.winner_source = "manual"
        s.add(rally)
        s.commit()
        s.refresh(rally)
        return rally


@router.get("/clips/{clip_id}/score")
def get_score(clip_id: str, golden_point: bool = True, best_of: int = 3) -> dict:
    """Score timeline derived from rally winners (event-sourced: edits to any
    rally winner recompute everything downstream)."""
    with session() as s:
        rallies = list(
            s.exec(
                select(Rally).where(Rally.clip_id == clip_id).order_by(Rally.index)
            )
        )
    timeline = score_timeline(
        [r.winner for r in rallies], golden_point=golden_point, best_of=best_of
    )
    return {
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
