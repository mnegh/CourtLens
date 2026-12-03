"""Job worker: polls the jobs table and runs pipeline stages one at a time.

Run as a separate process (`make worker`). A single worker serializes GPU
work naturally; the API process only enqueues jobs.
"""

import fcntl
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlmodel import select

from courtlens.config import DATA_DIR
from courtlens.db import init_db, session, write_session
from courtlens.db.models import Clip, Job
from courtlens.pipeline import events as events_stage
from courtlens.pipeline import (
    highlights, ingest, live_play, players, rallies, render_fx, render_trail, spin,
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


def _refresh_shots(clip_id, on_progress):
    from courtlens.pipeline.speed import compute_shots
    compute_shots(clip_id)
    on_progress(1.0)
    return {}


def _reconstruct_trajectory(clip_id, on_progress):
    from courtlens.pipeline.trajectory import run
    return run(clip_id, on_progress)


# stage name -> callable(clip_id, on_progress) -> metadata dict for the Clip row
STAGES = {
    "ingest": ingest.run,
    "refresh_shots": _refresh_shots,
    "reconstruct_trajectory": _reconstruct_trajectory,
    "detect_ball": _detect_ball,
    "detect_players": players.run,
    "detect_play_state": live_play.run,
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
    "refresh_shots": "infer_spin",
    "detect_ball": "detect_players",
    "detect_players": "build_track",
    "build_track": "detect_play_state",
    "detect_play_state": "detect_events",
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
    with write_session() as s:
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
        return job is None or job.status in ("cancelling", "cancelled")


def _run_job(job: Job) -> None:
    stage_fn = STAGES.get(job.stage)
    if stage_fn is None:
        _update_job(job.id, status="error", error=f"unknown stage: {job.stage}")
        return

    last_written = 0.0
    last_check = time.monotonic()

    def on_progress(p: float) -> None:
        # the progress callback doubles as the cancellation checkpoint: the
        # API flips the job row to "cancelling" and the stage aborts at its
        # next progress report (stages report often; model-load stretches
        # are the only multi-second blind spots)
        nonlocal last_written, last_check
        now = time.monotonic()
        if p >= 1.0 or now - last_check >= CANCEL_CHECK_S:
            last_check = now
            if _job_cancelled(job.id):
                raise JobCancelled()
        if p - last_written >= 0.02 or p >= 1.0:  # throttle DB writes
            last_written = p
            _update_job(job.id, progress=p)

    try:
        if _job_cancelled(job.id):
            raise JobCancelled()
        clip_fields = stage_fn(job.clip_id, on_progress) or {}
        # Commit completion and chain insertion together with the cancel check.
        with write_session() as s:
            current = s.get(Job, job.id)
            clip = s.get(Clip, job.clip_id)
            if current is None or current.status != "running" or clip is None:
                raise JobCancelled()
            clip_fields.setdefault("status", STAGE_DONE_STATUS.get(job.stage, "ready"))
            for key, value in clip_fields.items():
                if key in Clip.model_fields:
                    setattr(clip, key, value)
            current.status = "done"
            current.progress = 1.0
            current.updated_at = datetime.now(timezone.utc)
            s.add(clip)
            s.add(current)
            next_stage = CHAIN.get(job.stage)
            if next_stage:
                s.add(Job(clip_id=job.clip_id, stage=next_stage))
            s.commit()
        print(f"[worker] {job.stage} done for clip {job.clip_id}")
    except JobCancelled:
        _finish_cancel(job)
    except Exception as e:
        traceback.print_exc()
        with write_session() as s:
            current = s.get(Job, job.id)
            clip = s.get(Clip, job.clip_id)
            if current is not None:
                cancelled = current.status in ("cancelling", "cancelled")
                current.status = "cancelled" if cancelled else "error"
                current.error = None if cancelled else str(e)[:2000]
                current.updated_at = datetime.now(timezone.utc)
                s.add(current)
                if clip is not None and job.stage != "reconstruct_trajectory":
                    clip.status = "ready" if cancelled and job.stage != "ingest" else "error"
                    s.add(clip)
            s.commit()


def _finish_cancel(job: Job) -> None:
    with write_session() as s:
        current = s.get(Job, job.id)
        if current is not None:
            current.status = "cancelled"
            current.updated_at = datetime.now(timezone.utc)
            s.add(current)
        clip = s.get(Clip, job.clip_id)
        if clip is not None:
            clip.status = "error" if job.stage == "ingest" else "ready"
            s.add(clip)
        s.commit()
    print(f"[worker] {job.stage} cancelled for clip {job.clip_id}")


def _recover_jobs() -> None:
    """Only the process holding the worker lock may recover interrupted work.

    Retry the interrupted stage from its beginning; stages replace their
    artifacts. A committed completion already has its successor in the DB.
    """
    with write_session() as s:
        for job in s.exec(select(Job).where(Job.status.in_(("running", "cancelling")))):
            cancelling = job.status == "cancelling"
            job.status = "cancelled" if cancelling else "pending"
            job.progress = 0.0
            job.updated_at = datetime.now(timezone.utc)
            s.add(job)
            clip = s.get(Clip, job.clip_id)
            if clip is not None:
                clip.status = ("error" if job.stage == "ingest" else "ready") if cancelling else (
                    "ingesting" if job.stage == "ingest" else "ready"
                )
                s.add(clip)
        s.commit()


def main() -> None:
    init_db()
    # The application supports one GPU worker. Holding an OS lock makes
    # startup recovery safe even if a second worker is accidentally launched.
    with open(DATA_DIR / "worker.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another worker is already running")
        _recover_jobs()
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
