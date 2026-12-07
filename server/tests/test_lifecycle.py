"""API/worker regressions using an isolated SQLite DB and artifact directory."""
import json
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine, select

from courtlens import config, db, worker
from courtlens.court.calibrate import CalibrationResult
from courtlens.db.models import Calibration, Clip, Event, Job, Rally, Shot
from courtlens.main import app
from courtlens.pipeline import rallies, render_fx, speed


@pytest.fixture
def env(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.sqlite'}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(worker, "_STARTUP_FINGERPRINT", None)
    SQLModel.metadata.create_all(engine)
    cdir = config.clip_dir("clip")
    cdir.mkdir(parents=True)
    with db.session() as s:
        s.add(Clip(id="clip", original_name="test.mp4", status="ready",
                   width=640, height=360, fps=30, frame_count=100))
        s.commit()
    with TestClient(app) as client:
        yield client, cdir
    engine.dispose()


def add(*rows):
    with db.session() as s:
        for row in rows:
            s.add(row)
        s.commit()


def rows(model):
    with db.session() as s:
        return list(s.exec(select(model)))


def track(cdir):
    data = {"points": [[float(i), 5.] for i in range(100)],
            "segments": [[0, 99]], "fps": 30, "width": 640, "height": 360}
    (cdir / "track.json").write_text(json.dumps(data))


def calibration_result():
    return CalibrationResult([[.1, 0, 0], [0, .1, 0], [0, 0, 1]],
                             [[10, 0, 0], [0, 10, 0], [0, 0, 1]],
                             None, None, None, None, None, None, {}, [], [])


def test_delete_removes_all_dependents_and_files(env):
    client, cdir = env
    add(Calibration(clip_id="clip", points_json="{}", result_json="{}"),
        Event(clip_id="clip", frame=1, type="hit"),
        Shot(clip_id="clip", hit_frame=1, frames_used=3),
        Rally(clip_id="clip", index=0, start_frame=0, end_frame=10),
        Job(clip_id="clip", stage="detect_ball"))
    assert client.delete("/api/clips/clip").status_code == 204
    for model in (Clip, Calibration, Event, Shot, Rally, Job):
        assert rows(model) == []
    assert not cdir.exists()


def test_delete_waits_for_worker_cancellation(env, monkeypatch):
    client, cdir = env
    add(Job(clip_id="clip", stage="detect_ball"))
    job = worker._claim_next_job()
    assert client.delete("/api/clips/clip").status_code == 409
    assert client.post("/api/clips/clip/jobs/cancel").status_code == 200
    assert rows(Job)[0].status == "cancelling"
    assert client.delete("/api/clips/clip").status_code == 409
    monkeypatch.setitem(worker.STAGES, "detect_ball", lambda *_: {})
    worker._run_job(job)
    assert rows(Job)[0].status == "cancelled"
    assert client.delete("/api/clips/clip").status_code == 204


@pytest.mark.parametrize("report_progress", [True, False])
def test_late_cancel_never_launches_successor(env, monkeypatch, report_progress):
    client, _ = env
    add(Job(clip_id="clip", stage="detect_ball"))
    job = worker._claim_next_job()
    def stage(cid, progress):
        assert client.post(f"/api/clips/{cid}/jobs/cancel").status_code == 200
        if report_progress:
            progress(.99)  # inside the one-second throttle window
        return {}
    monkeypatch.setitem(worker.STAGES, "detect_ball", stage)
    worker._run_job(job)
    assert [(j.stage, j.status) for j in rows(Job)] == [("detect_ball", "cancelled")]


def test_startup_recovers_interrupted_stages_without_reviving_cancels(env, monkeypatch):
    add(Job(id="retry", clip_id="clip", stage="detect_ball", status="running", progress=.6),
        Job(id="cancel", clip_id="clip", stage="ingest", status="cancelling"))
    worker._recover_jobs()
    jobs = {j.id: j for j in rows(Job)}
    assert jobs["retry"].status == "pending"
    assert jobs["retry"].progress == 0
    assert jobs["cancel"].status == "cancelled"
    monkeypatch.setitem(worker.STAGES, "detect_ball", lambda *_: {})
    worker._run_job(worker._claim_next_job())
    worker._recover_jobs()
    assert [(j.stage, j.status) for j in rows(Job)].count(("detect_players", "pending")) == 1


@pytest.mark.parametrize("frame", [-101, -1, 100, 101])
def test_event_bounds_rejected_on_create_and_update(env, frame):
    client, cdir = env
    track(cdir)
    add(Event(id="event", clip_id="clip", frame=2, type="hit"))
    assert client.post("/api/clips/clip/events", json={"frame": frame, "type": "hit"}).status_code == 422
    assert client.patch("/api/events/event", json={"frame": frame}).status_code == 422
    assert rows(Event)[0].frame == 2
    assert rows(Job) == []


def test_events_require_existing_ingested_clip(env):
    client, _ = env
    assert client.post("/api/clips/missing/events", json={"frame": 0, "type": "hit"}).status_code == 404
    with db.session() as s:
        clip = s.get(Clip, "clip")
        clip.frame_count = None
        s.add(clip)
        s.commit()
    assert client.post("/api/clips/clip/events", json={"frame": 0, "type": "hit"}).status_code == 409


def test_confirm_preserves_analytics_but_reject_rebuilds(env, monkeypatch):
    client, cdir = env
    track(cdir)
    add(Event(id="hit", clip_id="clip", frame=1, type="hit"),
        Event(id="bounce", clip_id="clip", frame=20, type="floor_bounce"),
        Shot(clip_id="clip", hit_frame=1, frames_used=8, speed_kmh_3d=123, spin="topspin"),
        Rally(clip_id="clip", index=0, start_frame=1, end_frame=20, winner="near"))
    (cdir / "render_fx.mp4").write_bytes(b"old render")
    (cdir / "highlights").mkdir()
    (cdir / "highlights" / "manifest.json").write_text("{}")
    assert client.post("/api/events/hit/confirm").status_code == 200
    assert rows(Shot)[0].speed_kmh_3d == 123
    assert rows(Job) == []
    assert client.post("/api/events/bounce/reject").status_code == 200
    assert rows(Shot) == []
    assert not (cdir / "render_fx.mp4").exists()
    assert not (cdir / "highlights").exists()
    assert client.get("/api/clips/clip/score").json()["stale"]
    assert client.get("/api/clips/clip/score").json()["rallies"] == []
    assert client.get("/api/clips/clip/stats").status_code == 409
    # The real refresh stage rebuilds speeds without inheriting old physics.
    worker._run_job(worker._claim_next_job())
    assert rows(Shot)[0].speed_kmh_3d is None
    assert client.get("/api/clips/clip/shots").json() == []
    # Heavy inference/rendering is stubbed; real rally segmentation publishes results.
    for stage in ("infer_spin", "classify_strokes", "render_fx"):
        monkeypatch.setitem(worker.STAGES, stage, lambda *_: {})
    for _ in range(4):
        worker._run_job(worker._claim_next_job())
    assert not rows(Clip)[0].analytics_stale
    assert client.get("/api/clips/clip/shots").json()
    assert rows(Event)[1].source == "rejected"


@pytest.mark.parametrize("operation", ["move", "create", "delete", "restore"])
def test_substantive_event_changes_invalidate_and_enqueue(env, operation):
    client, cdir = env
    track(cdir)
    add(Event(id="event", clip_id="clip", frame=1, type="hit",
              source="rejected" if operation == "restore" else "manual"),
        Shot(clip_id="clip", hit_frame=1, frames_used=8, stroke="forehand"))
    if operation == "move":
        response = client.patch("/api/events/event", json={"frame": 2})
    elif operation == "create":
        response = client.post("/api/clips/clip/events", json={"frame": 99, "type": "hit"})
    elif operation == "delete":
        response = client.delete("/api/events/event")
    else:
        response = client.post("/api/events/event/confirm")
    assert response.status_code in (200, 201, 204), response.text
    assert rows(Shot) == []
    assert rows(Clip)[0].analytics_stale
    assert rows(Job)[0].stage == "refresh_shots"


def test_recalibration_invalidates_geometry_and_preserves_labels(env, monkeypatch):
    from courtlens.api import calibration
    client, cdir = env
    track(cdir)
    (cdir / "ball_raw.json").write_text("{}")
    for name in ("players.json", "heatmap.png", "heatmap_near_a.png", "render_trail.mp4", "render_fx.mp4",
                 "event_context.json", "service_speed_context.json"):
        (cdir / name).write_text("old")
    add(Event(id="event", clip_id="clip", frame=2, type="hit", source="manual", court_x=100),
        Shot(clip_id="clip", hit_frame=2, frames_used=3))
    monkeypatch.setattr(calibration, "calibrate", lambda *_: calibration_result())
    monkeypatch.setattr(calibration, "visible_court_polygon", lambda *_: [])
    response = client.post("/api/clips/clip/calibration", json={"points": {}, "refine": False})
    assert response.status_code == 200, response.text
    assert rows(Event)[0].source == "manual"
    assert rows(Event)[0].court_x is None
    assert rows(Shot) == []
    assert rows(Job)[0].stage == "detect_players"
    assert sorted(p.name for p in cdir.iterdir()) == ["ball_raw.json"]
    # Once the new track exists, reviewed events get the new geometry too.
    track(cdir)
    speed.compute_shots("clip")
    assert rows(Event)[0].court_x == pytest.approx(.2)


def test_active_jobs_block_edits_and_calibration(env, monkeypatch):
    from courtlens.api import calibration
    client, _ = env
    add(Job(clip_id="clip", stage="detect_players", status="cancelling"),
        Event(id="event", clip_id="clip", frame=2, type="hit"))
    monkeypatch.setattr(calibration, "calibrate", lambda *_: calibration_result())
    assert client.post("/api/clips/clip/calibration", json={"points": {}}).status_code == 409
    assert client.patch("/api/events/event", json={"frame": 3}).status_code == 409
    assert client.post("/api/clips/clip/analyze").status_code == 409


def test_manually_unscored_rally_survives_resegmentation(env, monkeypatch):
    _, cdir = env
    track(cdir)
    add(Rally(clip_id="clip", index=0, start_frame=1, end_frame=20,
              winner=None, winner_source="manual"))
    monkeypatch.setattr(rallies, "segment", lambda *_, **__: [
        {"start_frame": 1, "end_frame": 20, "suggested_winner": "far"}])
    rallies.run("clip", lambda _: None)
    assert rows(Rally)[0].winner is None
    assert rows(Rally)[0].winner_source == "manual"


def test_saved_scoring_settings_drive_api_and_render(env, monkeypatch):
    client, cdir = env
    track(cdir)
    # At deuce the next point is advantage, not a game under saved settings.
    for i, winner in enumerate(["near", "far"] * 3 + ["near"]):
        add(Rally(clip_id="clip", index=i, start_frame=i, end_frame=i + 1, winner=winner))
    response = client.patch("/api/clips/clip/score/settings", json={"golden_point": False, "best_of": 5})
    assert response.status_code == 200, response.text
    data = client.get("/api/clips/clip/score").json()
    assert data["best_of"] == 5
    assert data["final"]["points"]["near"] == "Ad"
    captured = []
    original = render_fx.ScoreboardDrawer
    def capture(rs, timeline, width, **kw):
        captured.extend(timeline)
        return original(rs, timeline, width, **kw)
    monkeypatch.setattr(render_fx, "ScoreboardDrawer", capture)
    monkeypatch.setattr(render_fx, "render_video", lambda *_: None)
    worker._run_job(worker._claim_next_job())
    assert captured[-1] == data["final"]
    assert client.patch("/api/clips/clip/score/settings", json={"golden_point": True, "best_of": 4}).status_code == 422


def test_existing_database_receives_scoring_and_staleness_columns(env):
    # Exercise the same additive migration path used on existing installations.
    with db.engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE clip DROP COLUMN golden_point")
        conn.exec_driver_sql("ALTER TABLE clip DROP COLUMN best_of")
        conn.exec_driver_sql("ALTER TABLE clip DROP COLUMN analytics_stale")
    db.init_db()
    db.init_db()  # safe to repeat on API and worker restart
    clip = rows(Clip)[0]
    assert clip.golden_point is True
    assert clip.best_of == 3
    assert clip.analytics_stale is False


def test_cancelled_render_keeps_previous_complete_video(tmp_path):
    import cv2
    import numpy as np
    from courtlens.effects.renderer import render_video

    src, dst = tmp_path / "input.mp4", tmp_path / "render.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    assert writer.isOpened()
    for _ in range(60):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    dst.write_bytes(b"previous complete video")
    def cancel(_):
        raise worker.JobCancelled()
    with pytest.raises(worker.JobCancelled):
        render_video(src, dst, lambda frame, _: frame, cancel)
    assert dst.read_bytes() == b"previous complete video"
    assert not (tmp_path / "render.partial.mp4").exists()
    render_video(src, dst, lambda frame, _: frame, lambda _: None)
    cap = cv2.VideoCapture(str(dst))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    cap.release()


def test_ingest_cancel_stops_encoder(monkeypatch):
    import io
    from courtlens.pipeline import ingest
    class Process:
        stdout = io.StringIO("out_time_us=500000\n")
        stderr = io.StringIO("")
        killed = waited = False
        def kill(self):
            self.killed = True
        def wait(self):
            self.waited = True
    proc = Process()
    monkeypatch.setattr(ingest.subprocess, "Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(ingest, "_tool", lambda name: name)
    def cancel(_):
        raise worker.JobCancelled()
    with pytest.raises(worker.JobCancelled):
        ingest._run_ffmpeg_with_progress([], 1., cancel)
    assert proc.killed and proc.waited


def test_fx_video_supports_head_no_cache_and_updates_etag_on_rerender(env):
    client, cdir = env
    assert client.head("/api/clips/clip/render/fx").status_code == 404

    fx = cdir / "render_fx.mp4"
    fx.write_bytes(b"old-render-bytes")
    h1 = client.head("/api/clips/clip/render/fx")
    assert h1.status_code == 200
    assert h1.content == b""
    assert h1.headers["cache-control"] == "no-cache"
    assert h1.headers["etag"]

    g1 = client.get("/api/clips/clip/render/fx")
    assert g1.status_code == 200
    assert g1.headers["cache-control"] == "no-cache"
    assert g1.content == b"old-render-bytes"

    fx.write_bytes(b"new-render-bytes-longer")
    h2 = client.head("/api/clips/clip/render/fx")
    assert h2.status_code == 200
    assert h2.headers["cache-control"] == "no-cache"
    assert h2.headers["etag"] != h1.headers["etag"]

    (cdir / "heatmap.png").write_bytes(b"\x89PNG")
    hm = client.get("/api/clips/clip/heatmap")
    assert hm.status_code == 200
    assert hm.headers["cache-control"] == "no-cache"
