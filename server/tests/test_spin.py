"""Spin fit round-trip: simulate spun 3D trajectories with the same physics
model, project through the synthetic camera, and check fit_shot + classify
recover the spin class and a parallax-free speed."""

import numpy as np
import pytest

from courtlens.pipeline.spin import (
    _simulate,
    classify,
    fit_shot,
    lifter_applies,
    flight_observations,
)
from test_events import camera, project

FPS = 60.0


def make_shot(k_m: float, v0=(1.0, 12.0, 3.0), p0=(4.0, 4.0, 1.2), n=30, noise=0.0, seed=0):
    pts3 = _simulate(np.array(p0), np.array(v0), k_m, n, 1.0 / FPS)
    img = project(pts3)
    if noise:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)
    return img, np.linalg.norm(v0)


def run_fit(img):
    k, rvec, tvec = camera()
    # deliberately rough guesses (what the stage derives from the homography)
    return fit_shot(
        img, FPS, k, None, rvec, tvec,
        p0_guess=np.array([4.5, 5.0, 1.0]),
        v0_guess=np.array([0.5, 10.0, 1.0]),
    )


@pytest.mark.parametrize(
    "k_m,expected",
    [(-0.012, "topspin"), (0.012, "backspin"), (0.0, "flat")],
)
def test_spin_classes_recovered(k_m, expected):
    img, true_speed = make_shot(k_m)
    fit = run_fit(img)
    assert fit is not None
    spin, conf = classify(fit["k_m"], fit["residual_px"])
    assert spin == expected, f"k_m fitted {fit['k_m']:.4f}"
    assert conf > 0.3
    # parallax-free speed within 5% on noise-free input
    assert abs(fit["speed_ms"] - true_speed) / true_speed < 0.05


def test_spin_with_pixel_noise():
    img, true_speed = make_shot(-0.012, noise=1.5)
    fit = run_fit(img)
    assert fit is not None
    spin, _ = classify(fit["k_m"], fit["residual_px"])
    assert spin == "topspin"
    assert abs(fit["speed_ms"] - true_speed) / true_speed < 0.15


def test_lifter_covers_rejected_anchored_fits():
    """The anchored fit wins when it converges, but a rejected one must
    not leave the shot with no 3D speed at all (task #72): a mistyped
    event gives a parallax-displaced anchor and a truncated flight, and
    the residual gate is where those shots died silently."""
    anchor = {"kind": "floor", "xy": (5.0, 15.0), "t": 0.4}
    assert lifter_applies(anchor, False) is True     # rejected -> rescue
    assert lifter_applies(anchor, True) is False     # good anchor wins
    assert lifter_applies(None, True) is True        # unanchored: lifter
    assert lifter_applies(None, False) is True


def test_garbage_input_rejected():
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 1000, (30, 2))
    fit = run_fit(img)
    if fit is not None:
        spin, conf = classify(fit["k_m"], fit["residual_px"])
        assert spin == "unknown" or conf < 0.3


def observation_track(fps=30):
    return dict(points=[[f, 100] for f in range(100)], accepted=[True]*100,
                segments=[[0, 99]], fps=fps)


def test_spin_flight_excludes_interpolation_next_contact_and_other_identity():
    t = observation_track()
    t['segments'] = [[0, 15], [16, 99]]
    t['accepted'][12] = False
    frames, anchor = flight_observations(t, 10, 30)
    assert frames == [11, 13, 14, 15]
    assert anchor is None
    t['segments'] = [[0, 99]]
    frames, anchor = flight_observations(t, 10, 20)
    assert 12 not in frames and frames[-1] == 19 and anchor == 20
    t['accepted'][20] = False
    assert flight_observations(t, 10, 20)[1] is None


def test_spin_launch_may_follow_occlusion_but_never_a_camera_cut():
    t = observation_track()
    t['segments'] = [[0, 9], [13, 99]]
    assert flight_observations(t, 10, 30)[0][0] == 13
    t['break_frames'] = [12]
    assert flight_observations(t, 10, 30) == ([], None)
    t.pop('break_frames')
    t['segments'] = [[0, 9], [15, 99]]
    assert flight_observations(t, 10, 30) == ([], None)


def test_spin_requires_observation_metadata_and_stops_at_adjacent_contact():
    t = observation_track()
    assert flight_observations(t, 10, 11) == ([], None)
    t.pop('accepted')
    assert flight_observations(t, 10, 30) == ([], None)
    t = observation_track()
    t['segments'] = []
    assert flight_observations(t, 10, 30) == ([], None)
    t.pop('segments')
    assert flight_observations(t, 10, 30) == ([], None)


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_spin_fallback_window_is_time_based(fps):
    frames, anchor = flight_observations(observation_track(fps), 0, None)
    assert abs(frames[-1]/fps - 40/30) <= 1/fps
    assert anchor is None


def test_spin_simulation_horizon_preserves_missing_observation_frames():
    all_points, _ = make_shot(0., n=30)
    offsets = list(range(0, 30, 2))
    k, rvec, tvec = camera()
    fit = fit_shot(all_points[offsets], FPS, k, None, rvec, tvec,
        p0_guess=np.array([4.5, 5., 1.]), v0_guess=np.array([.5, 10., 1.]),
        frame_offsets=offsets)
    assert fit is not None
    assert fit['n'] == 29  # duration, not the count of observations (15)


def test_spin_stage_uses_raw_evidence_and_clears_stale_results(tmp_path, monkeypatch):
    import json
    from sqlmodel import SQLModel, create_engine, select
    from courtlens import config, db
    from courtlens.db.models import Calibration, Shot, Event
    from courtlens.pipeline import spin
    from courtlens.models_ml.speed_lift import SpeedLifter

    engine = create_engine(f'sqlite:///{tmp_path}/spin.sqlite')
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(config, 'CLIPS_DIR', tmp_path/'clips')
    cdir = config.clip_dir('clip'); cdir.mkdir(parents=True)
    t = observation_track()
    t['points_raw'] = [[float(f), 10.] for f in range(100)]
    t['points'] = [[999., 999.]]*100
    t['segments'] = [[0, 29], [30, 99]]
    t['accepted'][2] = False
    (cdir/'track.json').write_text(json.dumps(t))
    k, rv, tv = camera()
    calibration = dict(camera_matrix=k.tolist(), rvec=rv.tolist(), tvec=tv.tolist(),
                       h_court_from_image=np.eye(3).tolist())
    with db.session() as s:
        s.add(Calibration(clip_id='clip', points_json='{}', result_json=json.dumps(calibration)))
        for f in (0, 40):
            s.add(Shot(clip_id='clip', hit_frame=f, frames_used=10, spin='topspin',
                       spin_confidence=.9, speed_kmh_3d=150, net_clearance_m=.7))
        s.add(Event(clip_id='clip', frame=40, type='hit'))
        s.add(Event(clip_id='clip', frame=41, type='floor_bounce'))
        s.commit()
    calls = []
    def reject(img, fps, *pose, **kwargs):
        calls.append((img, kwargs))
        return None
    monkeypatch.setattr(spin, 'fit_shot', reject)
    monkeypatch.setattr(SpeedLifter, 'available', staticmethod(lambda: False))
    spin.run('clip', lambda _: None)
    assert len(calls) == 1
    img, kwargs = calls[0]
    assert img[:, 0].tolist() == [1.] + list(np.arange(3., 30.))
    assert kwargs['anchor'] is None
    assert kwargs['v0_guess'][0] == pytest.approx(30.)  # two-frame gap, not doubled
    with db.session() as s:
        for shot in s.exec(select(Shot)):
            assert shot.speed_kmh_3d is None and shot.net_clearance_m is None
            assert shot.spin == 'unknown' and shot.spin_confidence == 0
    engine.dispose()


def test_hitter_launch_anchor_pins_high_smash_height_and_speed():
    import cv2
    from courtlens.pipeline.spin import init_p0_from_launch, launch_consistent_with_ray

    k, rvec, tvec = camera()
    # Overhead smash launched from z=2.4 m (far from the fixed z=1.0 m default)
    p0_true = np.array([4.0, 6.0, 2.4])
    v0_true = np.array([2.0, 18.0, -3.0])
    pts3 = _simulate(p0_true, v0_true, -0.015, 22, 1.0 / FPS)
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, k, None)
    img = proj.reshape(-1, 2)[2:]  # skip first 2 frames (contact occlusion)
    offs = list(range(len(img)))
    feet_xy = (4.2, 5.8)  # hitter feet near launch
    dt_hit = 2.0 / FPS

    assert launch_consistent_with_ray(img[0], feet_xy, dt_hit, k, None, rvec, tvec)
    assert not launch_consistent_with_ray(img[0], (9.5, 18.0), dt_hit, k, None, rvec, tvec)

    p0_g = init_p0_from_launch(img[0], feet_xy, k, None, rvec, tvec)
    assert p0_g is not None and abs(p0_g[2] - pts3[2, 2]) < 0.6

    fit = fit_shot(
        img, FPS, k, None, rvec, tvec,
        p0_guess=p0_g, v0_guess=np.array([1.0, 15.0, 0.0]),
        frame_offsets=offs, launch={"xy": feet_xy, "dt_hit": dt_hit},
    )
    assert fit is not None
    assert abs(fit["speed_ms"] - float(np.linalg.norm(v0_true))) / float(np.linalg.norm(v0_true)) < 0.12
    assert abs(fit["p0"][2] - pts3[2, 2]) < 0.25
    assert lifter_applies(None, True, launch={"xy": feet_xy, "dt_hit": dt_hit}) is False
    assert lifter_applies(None, False, launch={"xy": feet_xy, "dt_hit": dt_hit}) is True

