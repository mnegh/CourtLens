"""Job worker: polls the jobs table and runs pipeline stages one at a time.

Run as a separate process (`make worker`). A single worker serializes GPU
work naturally; the API process only enqueues jobs.
"""

import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlmodel import select

from courtlens.db import init_db, session
from courtlens.db.models import Clip, Job
from courtlens.pipeline import events as events_stage
from courtlens.pipeline import (
    highlights, ingest, players, rallies, render_fx, render_trail, spin,
    strokes, tracking,
)

POLL_INTERVAL_S = 1.0
CANCEL_CHECK_S = 1.0  # min seconds between cancellation checks


class JobCancelled(Exception):
    pass


def _detect_ball(clip_id, on_progress):
    # Deferred import: torch is heavy and only the worker needs it.
    from courtlens.pipeline import ball_detect
    return ball_detect.run(clip_id, on_progress)


# stage name -> callable(clip_id, on_progress) -> metadata dict for the Clip row
STAGES = {
    "ingest": ingest.run,
    "detect_ball": _detect_ball,
    "detect_players": players.run,
    "build_track": tracking.run,
    "detect_events": events_stage.run,
    "infer_spin": spin.run,
    "classify_strokes": strokes.run,
    "segment_rallies": rallies.run,
    "render_trail": render_trail.run,  # kept for re-render without events
    "render_fx": render_fx.run,
    "export_highlights": highlights.run,  # user-triggered, not chained
}

# Stage to auto-enqueue when one finishes.
CHAIN = {
    "detect_ball": "detect_players",
    "detect_players": "build_track",
    "build_track": "detect_events",
    "detect_events": "infer_spin",
    "infer_spin": "classify_strokes",
    "classify_strokes": "segment_rallies",
    "segment_rallies": "render_fx",
}

# Clip.status to set when a stage finishes.
STAGE_DONE_STATUS = {stage: "ready" for stage in STAGES}


def _code_fingerprint() -> float:
    """Newest mtime across the server package — cheap staleness signal."""
    root = Path(__file__).resolve().parent
    return max(p.stat().st_mtime for p in root.rglob("*.py"))


_STARTUP_FINGERPRINT = None


def _claim_next_job() -> Job | None:
    # Refuse to run stale code: four incidents of forgotten workers silently
    # processing jobs with outdated stages/logic. Exiting is the fix — the
    # supervisor (make dev / the operator) restarts with current code.
    global _STARTUP_FINGERPRINT
    current = _code_fingerprint()
    if _STARTUP_FINGERPRINT is None:
        _STARTUP_FINGERPRINT = current
    elif current > _STARTUP_FINGERPRINT:
        print(
            "[worker] source changed since startup — exiting so a fresh "
            "worker picks up the new code (restart me)."
        )
        raise SystemExit(3)
    with session() as s:
        job = s.exec(
            select(Job).where(Job.status == "pending").order_by(Job.created_at)
        ).first()
        if job is None:
            return None
        job.status = "running"
        job.updated_at = datetime.now(timezone.utc)
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


def _update_job(job_id: str, **fields) -> None:
    with session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        for k, v in fields.items():
            setattr(job, k, v)
        job.updated_at = datetime.now(timezone.utc)
        s.add(job)
        s.commit()


def _update_clip(clip_id: str, **fields) -> None:
    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            return
        for k, v in fields.items():
            setattr(clip, k, v)
        s.add(clip)
        s.commit()


def _job_cancelled(job_id: str) -> bool:
    with session() as s:
        job = s.get(Job, job_id)
        return job is not None and job.status == "cancelled"


def _run_job(job: Job) -> None:
    stage_fn = STAGES.get(job.stage)
    if stage_fn is None:
        _update_job(job.id, status="error", error=f"unknown stage: {job.stage}")
        return

    last_written = 0.0
    last_check = time.monotonic()

    def on_progress(p: float) -> None:
        # the progress callback doubles as the cancellation checkpoint: the
        # API flips the job row to "cancelled" and the stage aborts at its
        # next progress report (stages report often; model-load stretches
        # are the only multi-second blind spots)
        nonlocal last_written, last_check
        now = time.monotonic()
        if now - last_check >= CANCEL_CHECK_S:
            last_check = now
            if _job_cancelled(job.id):
                raise JobCancelled()
        if p - last_written >= 0.02 or p >= 1.0:  # throttle DB writes
            last_written = p
            _update_job(job.id, progress=p)

    try:
        clip_fields = stage_fn(job.clip_id, on_progress) or {}
        clip_fields.setdefault("status", STAGE_DONE_STATUS.get(job.stage, "ready"))
        _update_clip(job.clip_id, **clip_fields)
        _update_job(job.id, status="done", progress=1.0)
        print(f"[worker] {job.stage} done for clip {job.clip_id}")
        next_stage = CHAIN.get(job.stage)
        if next_stage:
            with session() as s:
                s.add(Job(clip_id=job.clip_id, stage=next_stage))
                s.commit()
    except JobCancelled:
        # status is already "cancelled" (the API set it); the chain stops
        # here and the clip goes back to usable
        _update_clip(job.clip_id, status="ready")
        print(f"[worker] {job.stage} cancelled for clip {job.clip_id}")
    except Exception as e:
        traceback.print_exc()
        if _job_cancelled(job.id):
            # a cancel that landed mid-stage can surface as an arbitrary
            # error (killed subprocess, half-written artifact) — honor it
            _update_clip(job.clip_id, status="ready")
            print(f"[worker] {job.stage} cancelled for clip {job.clip_id}")
            return
        _update_clip(job.clip_id, status="error")
        _update_job(job.id, status="error", error=str(e)[:2000])


def main() -> None:
    init_db()
    print("[worker] started, polling for jobs")
    while True:
        job = _claim_next_job()
        if job is None:
            time.sleep(POLL_INTERVAL_S)
            continue
        print(f"[worker] running {job.stage} for clip {job.clip_id}")
        _run_job(job)


if __name__ == "__main__":
    main()
