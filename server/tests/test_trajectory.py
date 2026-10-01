"""Trajectory contracts: time, evidence, geometry, and isolation from production."""
import json

import cv2
import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.models_ml.trajectory import camera_rays, encode_window
from courtlens.pipeline.trajectory import launch_speed, reconstruct, track_observations
from test_events import camera


def cal():
    k, rv, tv = camera()
    return {"camera_matrix": k.tolist(), "rvec": rv.tolist(), "tvec": tv.tolist(),
            "dist_coeffs": [0.]*5, "pose_reproj_error_px": 1.}


def path(t):
    t = np.asarray(t)
    return np.column_stack([4+t, 3+12*t-.4*t*t, 1+2*t-4.9*t*t])


def make_track(fps=30):
    times = np.arange(round(fps*2.4)+1)/fps
    k, rv, tv = camera()
    px = cv2.projectPoints(path(times), rv, tv, k, None)[0].reshape(-1, 2)
    track = {"fps": fps, "points": px.tolist(), "points_raw": px.tolist(),
             "accepted": [True]*len(times), "timestamps_s": times.tolist()}
    return track, px, times


class OracleModel:
    metadata = {"mode": "comparison_only", "real_speed_validation": False}
    sha256 = "oracle"
    def predict(self, windows):
        xyz = np.stack([path(w.times) for w in windows])
        probs = np.zeros((len(windows), 73, 4)); probs[:, :, 0] = 1
        return xyz, probs


def test_world_ray_recovers_points_at_and_above_camera_height():
    c = cal(); k, rv, tv = camera()
    xyz = np.array([[5., 10., 5.], [5., 10., 6.], [4., 8., 1.]])
    px = cv2.projectPoints(xyz, rv, tv, k, None)[0].reshape(-1, 2)
    origin, rays = camera_rays(px, c)
    distance = np.linalg.norm(xyz-origin, axis=1)
    np.testing.assert_allclose(origin+rays*distance[:, None], xyz, atol=1e-8)
    assert np.isfinite(rays).all()


def test_interpolated_track_points_are_not_measurements():
    track, px, times = make_track()
    observed = np.ones(len(times), bool); observed[9:18] = False
    original = encode_window(times, px, observed, cal(), get_spec("padel"))
    px[9:18] = 100000  # corrupt manufactured track points must not influence inference
    altered = encode_window(times, px, observed, cal(), get_spec("padel"))
    np.testing.assert_array_equal(original.features, altered.features)
    assert not original.observed[10:17].any()
    assert original.nearest_s[13] > .12


@pytest.mark.parametrize("fps", [25, 30, 50, 60])
def test_same_trajectory_has_same_launch_speed_across_frame_rates(fps):
    track, _, _ = make_track(fps)
    result = reconstruct(track, cal(), get_spec("padel"),
                         [{"frame": 0, "t": 0., "type": "hit"}], OracleModel())
    expected = np.linalg.norm([1, 12, 2])*3.6
    assert result["shots"][0]["speed_kmh"] == pytest.approx(expected, rel=1e-6)
    assert result["mode"] == "comparison_only"
    assert result["shots"][0]["synthetic_error_band_kmh"] is None


def test_speed_uses_actual_irregular_timestamps():
    t = np.array([0., .021, .063, .098, .142, .183, .25])
    assert launch_speed(t, path(t), 0) == pytest.approx(np.linalg.norm([1, 12, 2])*3.6)
    # Too little time before a contact is an explicit abstention.
    assert launch_speed(t, path(t), 0, .065) is None


def test_soft_false_bounce_does_not_cut_trajectory():
    track, _, _ = make_track()
    events = [{"frame": 0, "t": 0., "type": "hit"},
              {"frame": 3, "t": .1, "type": "floor_bounce", "confidence": .2}]
    result = reconstruct(track, cal(), get_spec("padel"), events, OracleModel())
    assert result["shots"][0]["speed_kmh"] == pytest.approx(np.linalg.norm([1, 12, 2])*3.6)


def test_contact_occlusion_withholds_speed():
    track, _, _ = make_track()
    track["accepted"][:7] = [False]*7
    result = reconstruct(track, cal(), get_spec("padel"),
                         [{"frame": 0, "t": 0., "type": "hit"}], OracleModel())
    assert result["shots"][0]["speed_kmh"] is None
    assert result["shots"][0]["reason"] == "insufficient_observed_points"
    assert result["points_3d"][0] is None


def test_poor_calibration_withholds_speed():
    track, _, _ = make_track(); calibration = cal(); calibration["pose_reproj_error_px"] = 20
    result = reconstruct(track, calibration, get_spec("padel"),
                         [{"frame": 0, "t": 0., "type": "hit"}], OracleModel())
    assert result["shots"][0]["reason"] == "poor_calibration"
    assert result["shots"][0]["speed_kmh"] is None


@pytest.mark.parametrize("failure", ["mask", "length", "time"])
def test_invalid_observation_metadata_is_rejected(failure):
    track, _, _ = make_track()
    if failure == "mask": del track["accepted"]
    elif failure == "length": track["accepted"] = [True]
    else: track["timestamps_s"][1] = -1
    with pytest.raises(ValueError): track_observations(track)


def test_checkpoint_roundtrip_keeps_full_sequence_and_metadata(tmp_path):
    import torch
    from courtlens.models_ml.trajectory import TrajectoryModel, MODEL_VERSION, RATE, make_network
    torch.set_num_threads(1)
    net = make_network(8)
    checkpoint = tmp_path/"model.pt"
    torch.save({"version": MODEL_VERSION, "rate": RATE, "hidden": 8,
                "state_dict": net.state_dict(), "metadata": {"mode": "comparison_only"}}, checkpoint)
    track, px, times = make_track()
    model = TrajectoryModel(checkpoint)
    window = encode_window(times, px, track["accepted"], cal(), get_spec("padel"))
    xyz, contacts = model.predict([window])
    assert xyz.shape == (1, 73, 3)
    assert contacts.shape == (1, 73, 4)
    np.testing.assert_allclose(contacts.sum(axis=-1), 1, atol=1e-6)
    assert np.isfinite(xyz).all()


# Reuse the isolated API/DB fixture; no real clip or model artifacts are modified.
from test_lifecycle import env, add, rows
from courtlens.db.models import Calibration, Clip, Event, Job, Shot
from courtlens import worker


def test_comparison_job_preserves_published_speeds_on_failure(env, monkeypatch):
    from courtlens.api import trajectory
    client, cdir = env
    track, _, _ = make_track()
    (cdir/"track.json").write_text(json.dumps(track))
    (cdir/"trajectory_candidate.pt").write_bytes(b"test")
    monkeypatch.setattr(trajectory, "WEIGHTS_DIR", cdir)
    add(Calibration(clip_id="clip", sport="padel", result_json=json.dumps(cal()), points_json="{}"),
        Shot(clip_id="clip", hit_frame=0, frames_used=8, speed_kmh_3d=77., confidence=.9))
    response = client.post("/api/clips/clip/trajectory/comparison")
    assert response.status_code == 202, response.text
    assert rows(Shot)[0].speed_kmh_3d == 77.
    def failure(*_): raise RuntimeError("candidate failed")
    monkeypatch.setitem(worker.STAGES, "reconstruct_trajectory", failure)
    worker._run_job(worker._claim_next_job())
    assert rows(Job)[0].status == "error"
    assert rows(Clip)[0].status == "ready"
    assert rows(Shot)[0].speed_kmh_3d == 77.


def test_comparison_summary_download_and_edit_invalidation(env):
    client, cdir = env
    track, _, _ = make_track(); (cdir/"track.json").write_text(json.dumps(track))
    artifact = {"mode": "comparison_only", "shots": [], "points_3d": [[1, 2, 3]],
                "model_metadata": {}, "model_sha256": "abc", "calibration_id": "cal"}
    (cdir/"trajectory_comparison.json").write_text(json.dumps(artifact))
    response = client.get("/api/clips/clip/trajectory/comparison")
    assert response.status_code == 200
    assert "points_3d" not in response.json()
    assert client.get("/api/clips/clip/trajectory").json()["points_3d"] == [[1, 2, 3]]
    add(Event(id="event", clip_id="clip", frame=1, type="hit"))
    assert client.patch("/api/events/event", json={"frame": 2}).status_code == 200
    assert client.get("/api/clips/clip/trajectory/comparison").status_code == 404


@pytest.mark.parametrize("cancel_at_publish", [False, True])
def test_comparison_stage_publishes_atomically_without_changing_shots(env, monkeypatch, cancel_at_publish):
    from courtlens.pipeline import trajectory
    client, cdir = env
    track, _, _ = make_track()
    (cdir/"track.json").write_text(json.dumps(track))
    checkpoint = cdir/"candidate.pt"; checkpoint.write_bytes(b"test")
    monkeypatch.setattr(trajectory, "MODEL_PATH", checkpoint)
    monkeypatch.setattr(trajectory, "TrajectoryModel", lambda _: OracleModel())
    add(Calibration(id="cal", clip_id="clip", sport="padel", result_json=json.dumps(cal()), points_json="{}"),
        Event(clip_id="clip", frame=0, type="hit", confidence=1.),
        Shot(clip_id="clip", hit_frame=0, frames_used=8, speed_kmh_3d=77., confidence=.9))
    artifact = cdir/"trajectory_comparison.json"
    def progress(p):
        if cancel_at_publish and (cdir/"trajectory_comparison.partial.json").exists():
            raise worker.JobCancelled()
    if cancel_at_publish:
        artifact.write_text('{"previous":true}')
        with pytest.raises(worker.JobCancelled): trajectory.run("clip", progress)
        assert json.loads(artifact.read_text()) == {"previous": True}
    else:
        trajectory.run("clip", progress)
        result = client.get("/api/clips/clip/trajectory/comparison").json()
        assert result["shots"][0]["speed_kmh"] == pytest.approx(np.linalg.norm([1, 12, 2])*3.6)
        assert result["shots"][0]["baseline_kmh"] == 77.
        assert result["model_sha256"] == "oracle"
        assert result["calibration_id"] == "cal"
    assert not (cdir/"trajectory_comparison.partial.json").exists()
    assert rows(Shot)[0].speed_kmh_3d == 77.


def test_comparison_requires_idle_ready_calibrated_clip_and_weights(env, monkeypatch):
    from courtlens.api import trajectory
    client, cdir = env
    monkeypatch.setattr(trajectory, "WEIGHTS_DIR", cdir)
    url = "/api/clips/clip/trajectory/comparison"
    assert client.post(url).status_code == 409
    track, _, _ = make_track(); (cdir/"track.json").write_text(json.dumps(track))
    assert client.post(url).status_code == 409
    add(Calibration(clip_id="clip", sport="padel", result_json=json.dumps(cal()), points_json="{}"))
    assert "weights" in client.post(url).json()["detail"]
    (cdir/"trajectory_candidate.pt").write_bytes(b"test")
    assert client.post(url).status_code == 202
    assert client.post(url).status_code == 409


def test_floor_violations_are_withheld_without_clipping():
    class Underground(OracleModel):
        def predict(self, windows):
            xyz, probs = super().predict(windows)
            xyz[:, :, 2] = -1
            return xyz, probs
    track, _, _ = make_track()
    result = reconstruct(track, cal(), get_spec('padel'),
                         [{'frame': 0, 't': 0., 'type': 'hit'}], Underground())
    assert result['shots'][0]['reason'] == 'below_floor'
    assert result['shots'][0]['speed_kmh'] is None
    assert all(p is None for p in result['points_3d'])
    assert result['inference']['path_window_below_floor_rejections'] > 0


def test_acceleration_and_fit_residual_reject_nonphysical_flights():
    from courtlens.pipeline.trajectory import flight_speed
    t = np.arange(6)/30
    p = path(t); p[:, 0] += 100*t*t
    assert flight_speed(t, p, 0)[1] == 'implausible_acceleration'
    p = path(t); p[2, 0] += 1
    assert flight_speed(t, p, 0)[1] == 'unstable_trajectory'


def test_contact_anchoring_is_invariant_to_clip_trim():
    class PhaseSensitiveModel(OracleModel):
        def predict(self, windows):
            # Mimic a model whose depth depends on position in its input window.
            xyz = np.stack([path(w.times-w.times[0]) for w in windows])
            probs = np.zeros((len(windows), 73, 4)); probs[:, :, 0] = 1
            return xyz, probs
    track, _, times = make_track()
    events = [{'frame': 30, 't': 1., 'type': 'hit'}]
    before = reconstruct(track, cal(), get_spec('padel'), events, PhaseSensitiveModel())
    cut = 12
    after_track = {k: (v[cut:] if isinstance(v, list) else v) for k, v in track.items()}
    after = reconstruct(after_track, cal(), get_spec('padel'), events, PhaseSensitiveModel())
    assert before['shots'][0]['speed_kmh'] is not None
    assert before['shots'][0] == after['shots'][0]


@pytest.mark.parametrize('boundary', ['segments', 'break_frames'])
def test_contact_fit_cannot_bridge_identity_or_camera_cut(boundary):
    track, _, times = make_track()
    if boundary == 'segments': track['segments'] = [[0, 2], [3, len(times)-1]]
    else: track['break_frames'] = [3]
    result = reconstruct(track, cal(), get_spec('padel'),
                         [{'frame': 0, 't': 0., 'type': 'hit'}], OracleModel())
    assert result['shots'][0]['speed_kmh'] is None
    assert result['shots'][0]['observed_points'] == 3


def test_later_identity_cannot_change_earlier_contact_inference():
    class ContextModel(OracleModel):
        def predict(self, windows):
            xyz, probs = super().predict(windows)
            for i, w in enumerate(windows):
                xyz[i, :, 0] *= 1+float(np.mean(w.rays[:, 0]))*.1
            return xyz, probs
    track, _, times = make_track()
    track['segments'] = [[0, 15], [16, len(times)-1]]
    evs = [{'frame': 0, 't': 0., 'type': 'hit'}]
    before = reconstruct(track, cal(), get_spec('padel'), evs, ContextModel())
    track['points_raw'][16:] = [[100., 100.]]*(len(times)-16)
    after = reconstruct(track, cal(), get_spec('padel'), evs, ContextModel())
    assert before['shots'][0]['speed_kmh'] is not None
    assert before['shots'][0] == after['shots'][0]


def test_verified_contact_ends_fit_but_weak_hint_does_not():
    track, _, _ = make_track()
    result = reconstruct(track, cal(), get_spec('padel'),
        [{'frame': 0, 't': 0., 'type': 'hit'},
         {'frame': 2, 't': .06, 'type': 'floor_bounce', 'source': 'confirmed'}], OracleModel())
    assert result['shots'][0]['speed_kmh'] is None


def test_empty_identity_metadata_does_not_enable_whole_clip_inference():
    track, _, _ = make_track(); track['segments'] = []
    result = reconstruct(track, cal(), get_spec('padel'),
                         [{'frame': 0, 't': 0., 'type': 'hit'}], OracleModel())
    assert result['shots'][0]['speed_kmh'] is None
    assert all(p is None for p in result['points_3d'])


