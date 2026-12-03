"""Live-play gate: event gating, dead-run rally splits, stage skip rules, classifier maths."""
import json

import numpy as np
import pytest

from courtlens.models_ml import live_play as lp
from courtlens.pipeline import live_play
from courtlens.pipeline.rallies import segment


def write_state(cdir, frames, p, thr=0.5):
    (cdir / "play_state.json").write_text(json.dumps(dict(frames=frames, p_live=p, threshold=thr)))


def test_gate_is_a_noop_without_play_state(tmp_path):
    evs = [dict(frame=5, type="hit")]
    assert live_play.gate_events(evs, tmp_path) == (evs, [])
    assert live_play.dead_runs(tmp_path, 100) == []


def test_gate_drops_events_in_dead_play(tmp_path):
    write_state(tmp_path, [0, 50, 100, 150], [0.9, 0.9, 0.1, 0.1])
    evs = [dict(frame=10, type="hit"), dict(frame=140, type="hit"), dict(frame=70, type="floor_bounce")]
    kept, removed = live_play.gate_events(evs, tmp_path)
    assert [e["frame"] for e in kept] == [10, 70]  # 70 interpolates to 0.58
    assert [e["frame"] for e in removed] == [140]


def test_dead_runs_are_maximal_and_interpolated(tmp_path):
    write_state(tmp_path, [0, 10, 20, 30], [0.9, 0.1, 0.1, 0.9])
    assert live_play.dead_runs(tmp_path, 31) == [(6, 24)]
    write_state(tmp_path, [0, 10], [0.1, 0.1])
    assert live_play.dead_runs(tmp_path, 15) == [(0, 14)]


def test_dead_run_between_events_splits_the_rally_and_bounds_it():
    points = [[100.0 + i, 200.0] for i in range(200)]
    hits = [dict(frame=10, type="hit"), dict(frame=30, type="hit"),
            dict(frame=70, type="hit"), dict(frame=90, type="hit")]
    assert len(segment(points, hits, 30.0)) == 1
    rallies = segment(points, hits, 30.0, dead_runs=[(40, 60)])
    assert [(r["start_frame"] <= 10, r["end_frame"]) for r in rallies][0] == (True, 39)
    assert len(rallies) == 2 and rallies[1]["start_frame"] == 61


def test_temporal_features_match_the_training_pooling():
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    f = lp.temporal_features(x, 2.0)  # +-1 s = 2 samples, +-3 s = 6
    assert f.shape == (10, 6)
    assert np.allclose(f[5, 2:4], x[3:8].mean(0))
    assert np.allclose(f[0, 4:6], x[0:7].mean(0))


def test_classifier_reproduces_logistic_on_pca(tmp_path):
    rng = np.random.default_rng(0)
    d, k = 6, 2
    w = dict(n_models=1, threshold=0.5, m0_scale_mean=rng.normal(size=d), m0_scale_scale=rng.uniform(1, 2, d),
             m0_pca_mean=rng.normal(size=d), m0_pca_components=rng.normal(size=(k, d)),
             m0_coef=rng.normal(size=(1, k)), m0_intercept=np.array([0.3]))
    np.savez(tmp_path / "w.npz", **w)
    X = rng.normal(size=(4, d))
    z = ((X - w["m0_scale_mean"]) / w["m0_scale_scale"] - w["m0_pca_mean"]) @ w["m0_pca_components"].T
    ref = 1 / (1 + np.exp(-(z @ w["m0_coef"].ravel() + 0.3)))
    assert np.allclose(lp.Classifier(tmp_path / "w.npz").predict(X), ref)


@pytest.mark.parametrize("case", ["disabled", "not padel", "no weights", "no CUDA"])
def test_stage_skips_and_clears_stale_output(tmp_path, monkeypatch, case):
    from courtlens import config
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path)
    cdir = config.clip_dir("c")
    cdir.mkdir(parents=True)
    write_state(cdir, [0], [0.0])
    monkeypatch.setattr(live_play, "ENABLED", case != "disabled")
    monkeypatch.setattr(live_play, "_sport", lambda _: "tennis" if case == "not padel" else "padel")
    monkeypatch.setattr(lp.Classifier, "available", staticmethod(lambda *a: case != "no weights"))
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: case != "no CUDA")
    assert live_play.run("c", lambda _: None) == {"skipped": case}
    assert not (cdir / "play_state.json").exists()


def test_hmm_smoothing_removes_a_blip_and_keeps_long_runs():
    p = np.r_[np.full(40, 0.1), 0.9, np.full(40, 0.1), np.full(60, 0.95), np.full(40, 0.05)]
    s = lp.hmm_smooth(p, 0.01)
    assert s[40] < 0.5  # one-sample live blip inside a dead stretch
    assert (s[90:135] > 0.5).all() and (s[150:] < 0.5).all()
    assert np.array_equal(lp.hmm_smooth(p, 0.0), p)
    assert lp.SWITCH == 0.01


def test_hmm_smoothing_of_a_constant_series_is_the_identity_side():
    s = lp.hmm_smooth(np.full(50, 0.8), 0.01)
    assert (s > 0.8).all()  # evidence accumulates; never flips state


def test_struct_classifier_and_fusion_maths(tmp_path):
    d = len(lp.STRUCT_FEATURES)
    rng = np.random.default_rng(1)
    payload = dict(
        features=list(lp.STRUCT_FEATURES),
        mean=rng.normal(size=d).tolist(),
        scale=rng.uniform(0.5, 2.0, d).tolist(),
        coef=rng.normal(size=d).tolist(),
        intercept=0.25,
        threshold=0.45,
        fuse_dino_weight=0.45,
        fuse_threshold=0.45,
    )
    wp = tmp_path / "struct.json"
    wp.write_text(json.dumps(payload))
    X = rng.normal(size=(5, d))
    z = (X - np.array(payload["mean"])) / np.array(payload["scale"])
    ref = 1.0 / (1.0 + np.exp(-(z @ np.array(payload["coef"]) + 0.25)))
    got = lp.StructClassifier(wp).predict(X)
    assert np.allclose(got, ref)
    fused = lp.fuse_probabilities(np.full(5, 0.2), got, 0.45)
    assert np.allclose(fused, 0.45 * 0.2 + 0.55 * got)


def test_worker_run_job_ignores_non_clip_stage_metadata(tmp_path, monkeypatch):
    from sqlmodel import SQLModel, create_engine, select
    from courtlens import config, db, worker
    from courtlens.db.models import Clip, Job

    engine = create_engine(f"sqlite:///{tmp_path}/w.sqlite")
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path / "clips")
    config.clip_dir("c1").mkdir(parents=True)
    with db.session() as s:
        s.add(Clip(id="c1", original_name="v.mp4", status="ready"))
        job = Job(id="j1", clip_id="c1", stage="detect_play_state", status="running")
        s.add(job)
        s.commit()
        s.refresh(job)
    worker._run_job(job)
    with db.session() as s:
        j = s.get(Job, "j1")
        c = s.get(Clip, "c1")
        nxt = s.exec(select(Job).where(Job.clip_id == "c1", Job.stage == "detect_events")).first()
        assert j.status == "done" and j.error is None
        assert c.status == "ready"
        assert nxt is not None and nxt.status == "pending"
    engine.dispose()


