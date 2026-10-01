"""Recovered serves publish only checked, stable estimates across pipeline stages."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from sqlmodel import SQLModel, create_engine, select

from courtlens import config, db
from courtlens.court.spec import get_spec
from courtlens.db.models import Calibration, Clip, Event, Shot
from courtlens.pipeline import service_speed, speed, spin


def case(index):
    c = json.loads((Path(__file__).parent/'fixtures/amateur_service_speed.json').read_text())[index]
    c['players'] = {int(k): v for k, v in c['players'].items()}
    return c


def evaluate(c):
    return service_speed.evaluate_service_speeds(c['track'], c['raw_candidates'],
        c['events'], c['players'], c['stride'], c['calibration'], get_spec('padel'), c['context'])


@pytest.mark.parametrize('index', [0, 1])
def test_source_flights_require_stability_without_mutating_evidence(index):
    c = case(index); before = deepcopy(c)
    r = evaluate(c)[30]
    assert c == before
    if c['expected_estimated']:
        assert r['status'] == 'estimated' and r['reason'] is None
        assert r['speed_kmh'] == pytest.approx(58.74630486, abs=.001)
        assert r['result']['boundary_launch']['checked']
        assert r['result']['launch_stability']['status'] == 'stable'
    else:
        assert r['status'] == 'withheld' and r['speed_kmh'] is None
        assert r['reason'] == 'launch_stability_inconclusive'
    # These values are regression checks, not measured speed truth.


@pytest.mark.parametrize('fault', ['raw', 'players', 'camera', 'cut', 'clock', 'contact'])
def test_changed_evidence_withholds_previously_stable_estimate(fault):
    c = case(1)
    if fault == 'raw': c['raw_candidates'] = None
    if fault == 'players': c['players'] = {}
    if fault == 'camera': c['calibration'] = None
    if fault == 'cut': c['track']['break_frames'] = [31]
    if fault == 'clock': c['track']['timestamps_s'][32] += .01
    if fault == 'contact': c['track']['accepted'][30] = False
    r = evaluate(c)[30]
    assert r['status'] == 'withheld' and r['speed_kmh'] is None and r['reason']


@pytest.mark.parametrize('fault', ['disabled', 'manual', 'duplicate', 'removed'])
def test_route_is_opt_in_and_does_not_override_reviewed_or_ambiguous_events(fault):
    c = case(1)
    if fault == 'disabled': c['context'].pop('experimental_service_boundary_speeds')
    if fault == 'manual': c['events'][0]['source'] = 'manual'
    if fault == 'duplicate': c['events'].append(deepcopy(c['events'][0]))
    if fault == 'removed': c['events'].pop(0)
    assert evaluate(c) == {}


@pytest.fixture
def pipeline_env(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path/'test.sqlite'}")
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(config, 'CLIPS_DIR', tmp_path/'clips')
    SQLModel.metadata.create_all(engine)
    cdir = config.clip_dir('clip'); cdir.mkdir(parents=True)
    yield cdir
    engine.dispose()


def seed(cdir, c):
    for name, value in [('track', c['track']), ('ball_raw', {'candidates': c['raw_candidates']}),
                        ('players', {'frames': c['players'], 'stride': c['stride']}),
                        ('event_context', c['context'])]:
        (cdir/(name+'.json')).write_text(json.dumps(value))
    with db.session() as s:
        s.add(Clip(id='clip', original_name='source.mp4', fps=25, frame_count=61))
        s.add(Calibration(clip_id='clip', sport='padel', points_json='{}', result_json=json.dumps(c['calibration'])))
        for e in c['events']:
            s.add(Event(**{**e, 'clip_id': 'clip'}))
        s.commit()


def target_shot():
    with db.session() as s:
        return s.exec(select(Shot).where(Shot.hit_frame == 30)).one()


def assert_metric(shot, expected):
    assert shot.speed_kmh is None and shot.speed_kmh_3d == expected
    assert shot.spin == 'unknown' and shot.spin_confidence == 0
    assert shot.net_clearance_m is None and shot.confidence == 0


def poison():
    with db.session() as s:
        shot = s.exec(select(Shot).where(Shot.hit_frame == 30)).one()
        shot.speed_kmh = 210; shot.speed_kmh_3d = 180
        shot.spin = 'topspin'; shot.spin_confidence = .99; shot.net_clearance_m = 2
        shot.confidence = .99
        s.add(shot); s.commit()


@pytest.mark.parametrize('index', [0, 1])
def test_speed_then_spin_preserve_estimation_or_abstention(pipeline_env, monkeypatch, index):
    c = case(index); seed(pipeline_env, c)
    speed.compute_shots('clip')
    expected = 58.7 if c['expected_estimated'] else None
    initial = target_shot(); assert_metric(initial, expected)
    assert initial.speed_px_s > 0
    # A stale legacy result must be replaced on spin-only recomputation too.
    poison()
    from courtlens.models_ml.speed_lift import SpeedLifter
    monkeypatch.setattr(SpeedLifter, 'available', staticmethod(lambda: False))
    def reject_legacy_fit(*args, **kwargs):
        pytest.fail('managed serve reached legacy physics fallback')
    monkeypatch.setattr(spin, 'fit_shot', reject_legacy_fit)
    spin.run('clip', lambda _: None)
    assert_metric(target_shot(), expected)
    audit = json.loads((pipeline_env/'service_speed_context.json').read_text())
    assert len(audit['input_sha256']) == 6
    assert audit['shots'][0]['status'] == ('estimated' if expected else 'withheld')
    # Raw evidence disappears after the valid computation: never reuse the number.
    (pipeline_env/'ball_raw.json').unlink()
    poison(); spin.run('clip', lambda _: None)
    assert_metric(target_shot(), None)


def test_missing_camera_clears_stale_result_before_spin_early_return(pipeline_env):
    c = case(1); seed(pipeline_env, c); speed.compute_shots('clip'); poison()
    with db.session() as s:
        cal = s.exec(select(Calibration)).one(); s.delete(cal); s.commit()
    spin.run('clip', lambda _: None)
    assert_metric(target_shot(), None)
    audit = json.loads((pipeline_env/'service_speed_context.json').read_text())
    assert audit['shots'][0]['reason'] == 'missing_camera_pose'


def test_disabled_route_removes_obsolete_audit_without_touching_shots(pipeline_env):
    (pipeline_env/'service_speed_context.json').write_text('{}')
    shot = Shot(clip_id='clip', hit_frame=30, frames_used=5, speed_kmh=40, speed_kmh_3d=50)
    before = shot.model_dump()
    assert service_speed.update_service_speeds(pipeline_env, {}, [], [shot], None, None) == set()
    assert shot.model_dump() == before
    assert not (pipeline_env/'service_speed_context.json').exists()
