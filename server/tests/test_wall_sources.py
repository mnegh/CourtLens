"""Wall readings excluded by events.WALL_SOURCES only extend rallies."""
import json

import pytest

from courtlens.pipeline import events, rallies
from courtlens.pipeline.rallies import segment


def test_walls_are_not_emitted_by_default():
    assert events.WALL_SOURCES == ()


def test_wall_kink_activity_extends_but_never_starts_a_rally():
    points = [[100.0 + i, 200.0] for i in range(300)]
    hits = [dict(frame=10, type="hit"), dict(frame=200, type="hit")]
    # 190 frames between the hits > QUIET_GAP_S at 30 fps -> two rallies
    assert len(segment(points, hits, 30.0)) == 2
    # wall kinks in the gap keep it one rally
    assert len(segment(points, hits, 30.0, activity_frames=[60, 110, 160])) == 1
    # kinks alone never make a rally
    assert segment(points, [], 30.0, activity_frames=[60, 110, 160]) == []


@pytest.mark.parametrize("enabled", [True, False])
def test_rally_stage_reads_unused_wall_kinks(tmp_path, monkeypatch, enabled):
    from sqlmodel import SQLModel, create_engine

    from courtlens import config, db
    from courtlens.db.models import Event
    engine = create_engine(f"sqlite:///{tmp_path}/walls.sqlite")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(rallies, "RALLY_WALL_ACTIVITY", enabled)
    SQLModel.metadata.create_all(engine)
    directory = config.clip_dir("walls")
    directory.mkdir(parents=True)
    track = dict(points=[[100.0 + i, 200.0] for i in range(300)], fps=30.0, width=1920, height=1080)
    (directory / "track.json").write_text(json.dumps(track))
    (directory / "event_context.json").write_text(json.dumps({"unused_wall_kinks": [60, 110, 9999]}))
    with db.session() as s:
        for f in (10, 200):
            s.add(Event(clip_id="walls", frame=f, type="hit", confidence=0.9, source="auto"))
        s.commit()
    seen = []
    original = rallies.segment

    def spy(*args, **kwargs):
        seen.extend(kwargs["activity_frames"])
        return original(*args, **kwargs)

    monkeypatch.setattr(rallies, "segment", spy)
    try:
        rallies.run("walls", lambda _: None)
        assert sorted(seen) == ([60, 110] if enabled else [])  # out-of-range kink dropped
    finally:
        engine.dispose()
