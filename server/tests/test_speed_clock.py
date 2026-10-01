"""Elapsed-time regressions for published and comparison speed estimators."""
import json

import numpy as np
import pytest
from sqlmodel import SQLModel, create_engine, select

from courtlens import config, db
from courtlens.db.models import Calibration, Event, Shot
from courtlens.pipeline import speed, spin
from courtlens.pipeline.track_clock import track_timestamps
from courtlens.pipeline.trajectory import track_observations
from courtlens.models_ml.speed_lift import lift_features, SpeedLifter
from courtlens.court.calibrate import CourtMapper
from test_events import camera, project


@pytest.fixture
def clock_env(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path/'clock.sqlite'}")
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(config, 'CLIPS_DIR', tmp_path/'clips')
    directory = config.clip_dir('clock'); directory.mkdir(parents=True)
    yield directory
    engine.dispose()


def write_track(directory, times, origin=0.):
    points = np.column_stack((20+300*np.array(times), np.full(len(times), 100.)))
    track = dict(fps=30., points=points.tolist(), accepted=[True]*len(times),
                 segments=[[0, len(times)-1]], timestamps_s=(origin+np.array(times)).tolist())
    (directory/'track.json').write_text(json.dumps(track))
    return track


@pytest.mark.parametrize('origin', [0., 1500.])
def test_ground_speed_uses_elapsed_seconds_and_bounds_window(clock_env, origin):
    # Delayed observations have twice the nominal frame spacing. A later point
    # belongs outside the nominal 8/30-second window and must not enter its fit.
    times = np.arange(12)/15.
    track = write_track(clock_env, times, origin)
    track['points'][5] = [10000., 9000.]
    (clock_env/'track.json').write_text(json.dumps(track))
    with db.session() as s:
        s.add(Event(clip_id='clock', frame=0, type='hit'))
        s.add(Calibration(clip_id='clock', points_json='{}', result_json=json.dumps(
            dict(h_court_from_image=[[.01,0,0],[0,.01,0],[0,0,1]]))))
        s.commit()
    assert speed.compute_shots('clock') == 1
    with db.session() as s:
        shot = s.exec(select(Shot)).one()
        assert shot.frames_used == 4
        assert shot.speed_px_s == pytest.approx(300., abs=1e-7)
        assert shot.speed_kmh == pytest.approx(10.8, abs=1e-7)


@pytest.mark.parametrize('fault', ['duplicate', 'reverse', 'nan', 'short', 'matrix', 'null', 'fps'])
def test_invalid_clock_never_silently_falls_back_to_nominal_fps(fault):
    track = dict(fps=30., points=[[1.,2.]]*5, accepted=[True]*5,
                 timestamps_s=[0.,.04,.08,.12,.16])
    if fault=='duplicate': track['timestamps_s'][2]=.04
    if fault=='reverse': track['timestamps_s'][2]=-.1
    if fault=='nan': track['timestamps_s'][2]=float('nan')
    if fault=='short': track['timestamps_s'].pop()
    if fault=='matrix': track['timestamps_s']=[[x] for x in track['timestamps_s']]
    if fault=='null': track['timestamps_s']=None
    if fault=='fps': track['fps']=0.
    with pytest.raises(ValueError): track_timestamps(track, 5)
    with pytest.raises(ValueError): track_observations(track)


def test_spin_support_and_anchor_use_actual_elapsed_time():
    track = dict(fps=30., points=[[f,100.] for f in range(60)],
                 accepted=[True]*60, segments=[[0,59]],
                 timestamps_s=(100+np.arange(60)*.1).tolist())
    frames, anchor = spin.flight_observations(track, 0, 15)
    assert frames == list(range(1,14)) and anchor is None
    track['accepted'][1]=False
    assert spin.flight_observations(track, 0, 15)==([],None)  # .2 seconds hidden


def test_spin_and_lifter_receive_same_observed_clock_and_anchor(clock_env, monkeypatch):
    times = np.r_[0., np.cumsum(np.tile([.02,.06], 15))]
    track = write_track(clock_env, times, 1200.)
    track['accepted'][2] = False
    (clock_env/'track.json').write_text(json.dumps(track))
    k, rv, tv = camera()
    calibration=dict(camera_matrix=k.tolist(), rvec=rv.tolist(), tvec=tv.tolist(),
                     h_court_from_image=np.eye(3).tolist())
    with db.session() as s:
        s.add(Calibration(clip_id='clock', sport='padel', points_json='{}', result_json=json.dumps(calibration)))
        s.add(Event(clip_id='clock', frame=20, type='floor_bounce'))
        s.add(Shot(clip_id='clock', hit_frame=0, frames_used=8))
        s.commit()
    calls=[]
    def reject(img, fps, *pose, **kwargs):
        calls.append(('fit', img.copy(), kwargs)); return None
    def lift(self, img, offsets, fps, mapper, pose, fit, **kwargs):
        calls.append(('lift', img.copy(), kwargs)); return None
    monkeypatch.setattr(spin, 'fit_shot', reject)
    monkeypatch.setattr(SpeedLifter, 'available', staticmethod(lambda:True))
    monkeypatch.setattr(SpeedLifter, '__init__', lambda self:None)
    monkeypatch.setattr(SpeedLifter, 'predict_speed', lift)
    spin.run('clock', lambda _:None)
    assert [c[0] for c in calls]==['fit','lift']
    selected=[1]+list(range(3,20))
    expected=times[selected]-times[1]
    for _,img,kwargs in calls:
        np.testing.assert_allclose(kwargs['time_offsets_s'],expected,atol=1e-12)
        np.testing.assert_allclose(img,np.array(track['points'])[selected])
    assert calls[0][2]['v0_guess'][0]==pytest.approx(300.)
    assert calls[0][2]['anchor']['t']==pytest.approx(times[20]-times[1])


def test_lifter_features_have_correct_units_with_uneven_observations():
    times=np.array([0.,.02,.08,.10,.18,.22,.30,.34,.42])
    img=np.column_stack((2+5*times,np.full(len(times),4.)))
    mapper=CourtMapper(dict(h_court_from_image=np.eye(3).tolist()))
    k,rv,tv=camera();pose=(k,None,rv,tv)
    features,velocity=lift_features(img,list(range(len(times))),30.,mapper,pose,None,
                                   time_offsets_s=times)
    assert velocity==pytest.approx(5.)
    assert features[1]==pytest.approx(.42)
    np.testing.assert_allclose(features[2:6],5.,atol=1e-12)


def test_physics_samples_fractional_times_without_rounding_observations():
    # Independently sample a fine-step trajectory at non-frame-aligned times.
    times=np.array([0.,.027,.051,.089,.124,.158,.201,.236,.279,.313,.358,.391,.437,.481])
    p0=np.array([4.,4.,1.]);v0=np.array([1.,12.,3.])
    path=spin._simulate(p0,v0,0.,601,.001)
    points=np.column_stack([np.interp(times,np.arange(601)*.001,path[:,j]) for j in range(3)])
    img=project(points);k,rv,tv=camera()
    fit=spin.fit_shot(img,60.,k,None,rv,tv,p0,v0,time_offsets_s=times)
    assert fit is not None
    assert fit['residual_px'] < 1.
    assert fit['speed_ms']==pytest.approx(np.linalg.norm(v0),rel=.08)
    assert fit['n']==30  # ceil(.481*60)+1, not 14 observed samples
