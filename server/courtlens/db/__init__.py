from contextlib import contextmanager

from sqlalchemy import event, text
from sqlmodel import Session, SQLModel, create_engine, select

from courtlens.config import DB_PATH, ensure_dirs
from courtlens.db import models as models  # noqa: F401  (register tables)

ensure_dirs()

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False, "timeout": 30},
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _record):
    # WAL lets the API and worker processes write concurrently.
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.close()


# Columns added after a table already shipped: create_all() won't add them.
_MIGRATIONS = [
    ("clip", "golden_point", "BOOLEAN NOT NULL DEFAULT 1"),
    ("clip", "best_of", "INTEGER NOT NULL DEFAULT 3"),
    ("clip", "analytics_stale", "BOOLEAN NOT NULL DEFAULT 0"),
    ("event", "player", "TEXT"),
    ("shot", "net_clearance_m", "FLOAT"),
    ("shot", "is_serve", "BOOLEAN DEFAULT 0"),
    ("shot", "player", "TEXT"),
    ("shot", "stroke", "TEXT"),
    ("shot", "stroke_confidence", "FLOAT"),
    ("event", "player_id", "TEXT"),
    ("shot", "player_id", "TEXT"),
    ("shot", "serve_in_box", "BOOLEAN"),
]


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    with engine.connect() as conn:
        for table, column, ctype in _MIGRATIONS:
            cols = [
                r[1]
                for r in conn.exec_driver_sql(f"PRAGMA table_info({table})")
            ]
            if cols and column not in cols:
                conn.exec_driver_sql(
                    f"ALTER TABLE {table} ADD COLUMN {column} {ctype}"
                )
        conn.commit()


@contextmanager
def session():
    with Session(engine) as s:
        yield s


@contextmanager
def write_session():
    """Serialize read/check/write operations across the API and worker."""
    with Session(engine) as s:
        s.execute(text("BEGIN IMMEDIATE"))
        yield s


# Review states that describe something that actually happened. "rejected"
# rows stay in the table as negative training data, so every consumer of
# events must go through clip_events() rather than selecting Event directly.
REAL_SOURCES = ("auto", "manual", "confirmed")


def clip_events(clip_id: str):
    """Ordered real events for a clip (rejected rows are labels, not events)."""
    from courtlens.db.models import Event

    return (
        select(Event)
        .where(Event.clip_id == clip_id, Event.source.in_(REAL_SOURCES))  # type: ignore[attr-defined]
        .order_by(Event.frame)  # type: ignore[attr-defined]
    )
