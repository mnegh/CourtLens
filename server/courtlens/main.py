from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from courtlens.api import calibration, clips, events, jobs, score, stats, trajectory
from courtlens.config import WEB_DIST, ensure_dirs
from courtlens.db import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_dirs()
    init_db()
    yield


app = FastAPI(title="courtlens", lifespan=lifespan)
app.include_router(clips.router)
app.include_router(calibration.router)
app.include_router(events.router)
app.include_router(jobs.router)
app.include_router(score.router)
app.include_router(stats.router)
app.include_router(trajectory.router)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


# Production: serve the built SPA. In dev, Vite serves the frontend and
# proxies /api here, so this mount is simply absent.
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
