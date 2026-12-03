"""Server-sent events stream of job progress.

One global stream: every tick it sends `data: {<clip_id>: [jobs...]}` for
clips whose jobs changed, so the UI replaces its per-clip job lists instead
of polling GET /clips/{id}/jobs. The first tick is a full sync of every
clip that has jobs; afterwards only deltas go out, plus a comment
heartbeat so proxies don't kill the idle connection.
"""

import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from sqlmodel import select

from courtlens.db import session
from courtlens.db.models import Job

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

TICK_S = 1.0
HEARTBEAT_S = 15.0


def _snapshot() -> dict[str, list[dict]]:
    with session() as s:
        jobs = list(s.exec(select(Job).order_by(Job.created_at)))
    by_clip: dict[str, list[dict]] = {}
    for j in jobs:
        by_clip.setdefault(j.clip_id, []).append(j.model_dump(mode="json"))
    return by_clip


@router.get("/stream")
async def stream_jobs(request: Request) -> StreamingResponse:
    async def gen():
        sent: dict[str, str] = {}
        idle = 0.0
        first = True
        while not await request.is_disconnected():
            snap = await asyncio.to_thread(_snapshot)
            delta = {}
            for cid, jobs in snap.items():
                enc = json.dumps(jobs)
                if first or sent.get(cid) != enc:
                    delta[cid] = jobs
                    sent[cid] = enc
            for cid in set(sent) - set(snap):  # clip deleted
                del sent[cid]
                delta[cid] = []
            if delta:
                yield f"data: {json.dumps(delta)}\n\n"
                idle = 0.0
            else:
                idle += TICK_S
                if idle >= HEARTBEAT_S:
                    yield ": ping\n\n"
                    idle = 0.0
            first = False
            await asyncio.sleep(TICK_S)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
