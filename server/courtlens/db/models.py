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
    golden_point: bool = True
    best_of: int = 3
    analytics_stale: bool = False
    created_at: datetime = Field(default_factory=_now)


class Calibration(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    sport: str = "padel"
    # JSON blobs (SQLite): clicked points, homographies, camera model
    points_json: str  # {keypoint_id: [u, v]}
    result_json: str  # serialized CalibrationResult
    created_at: datetime = Field(default_factory=_now)


class Event(SQLModel, table=True):
    """A moment in the rally: racket hit, floor bounce, wall bounce.

    `source` is also the review state, and every value except "auto" is a
    training row for the event classifier:
      auto       detector output; replaced on every re-analysis
      manual     human-created, or an auto event a human re-typed
      confirmed  auto event a human endorsed as correct
      rejected   auto event a human says did not happen — kept as a
                 NEGATIVE row, excluded from every consumer, and it
                 suppresses re-detection at that frame

    Anything a human touched survives re-analysis (see
    pipeline/events.suppress_reviewed), so a reviewed clip stays reviewed.
    Consumers must read events through db.clip_events(), never a bare
    select, or rejected rows leak back in as real events.
    """

    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    frame: int
    type: str  # hit | floor_bounce | wall_bounce
    confidence: float = 1.0
    source: str = "auto"  # auto | manual | confirmed | rejected
    player: str | None = None  # near | far (side attribution for hits)
    # persistent identity of the hitter (near_a/near_b/far_a/far_b) when
    # the nearest detection carries one — see pipeline/players.py
    player_id: str | None = None
    # Court-plane position (meters) at the event frame, when calibrated
    court_x: float | None = None
    court_y: float | None = None
    created_at: datetime = Field(default_factory=_now)


class Shot(SQLModel, table=True):
    """Derived per-hit stats; recomputed whenever events change."""

    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    hit_frame: int
    frames_used: int
    speed_px_s: float | None = None
    speed_kmh: float | None = None  # None until the clip is calibrated
    # From the 3D physics fit (infer_spin): parallax-corrected speed + spin
    speed_kmh_3d: float | None = None
    spin: str | None = None  # topspin | backspin | flat | unknown
    spin_confidence: float | None = None
    # Analytics
    net_clearance_m: float | None = None  # min height over the sagged tape (3D fit)
    is_serve: bool = False  # rally-opening hit struck from serve depth
    # Serve's first bounce landed in the opposite service box (assistive,
    # never authoritative). None: not a serve / bounce or coords missing.
    serve_in_box: bool | None = None
    player: str | None = None  # near | far (inherited from the hit event)
    player_id: str | None = None  # near_a/... identity (from the hit event)
    stroke: str | None = None  # forehand | backhand | volley | serve | unknown
    stroke_confidence: float | None = None
    confidence: float = 0.0
    created_at: datetime = Field(default_factory=_now)


class Rally(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    index: int  # rally order within the clip
    start_frame: int
    end_frame: int
    winner: str | None = None  # near | far | None (unscored)
    winner_source: str = "auto"  # auto (suggestion) | manual (user-confirmed)
    created_at: datetime = Field(default_factory=_now)


class Job(SQLModel, table=True):
    id: str = Field(default_factory=_id, primary_key=True)
    clip_id: str = Field(index=True, foreign_key="clip.id")
    stage: str  # ingest | detect_ball | ... (pipeline stages)
    status: str = Field(default="pending", index=True)  # pending | running | cancelling | done | error | cancelled
    progress: float = 0.0  # 0..1
    error: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
