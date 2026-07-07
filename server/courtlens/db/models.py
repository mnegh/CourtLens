import uuid
from datetime import datetime, timezone

from sqlmodel import Field, SQLModel


def _id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Clip(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    original_name: str
    status: str = "uploaded"  # uploaded | ingesting | ready | error
    # Filled by ingest:
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    frame_count: int | None = None
    has_audio: bool | None = None
    warning: str | None = None
    created_at: datetime = Field(default_factory=_now)


class Calibration(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    sport: str = "padel"
    # JSON blobs (SQLite): clicked points, homographies, camera model
    points_json: str  # {keypoint_id: [u, v]}
    result_json: str  # serialized CalibrationResult
    created_at: datetime = Field(default_factory=_now)


class Job(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    stage: str  # ingest | detect_ball | ... (pipeline stages)
    status: str = Field(default="pending", index=True)  # pending | running | done | error
    progress: float = 0.0  # 0..1
    error: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
