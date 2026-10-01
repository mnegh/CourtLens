"""Contact continuity across a preserved tracker boundary, using real windows."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.boundary_launch import validate_boundary_launch, fit_with_boundary_context


def case(index=0):
    c = json.loads((Path(__file__).parent/'fixtures/amateur_boundary_launch.json').read_text())[index]
    c['players'] = {int(k): v for k, v in c['players'].items()}
    return c


def check(c):
    return validate_boundary_launch(c['track'], c['selection'], c['result'],
        c['calibration'], c['events'], c['players'], c['stride'])


def test_observed_backhand_meets_fitted_launch_without_changing_speed_or_track():
    c = case(); original = deepcopy(c); r = check(c)
    assert c == original
    assert r['speed_kmh'] == c['result']['speed_kmh']
    assert not r['launch_continuity']['checked']
    assert r['boundary_launch']['checked'] and r['boundary_launch']['reason'] is None
    assert r['boundary_launch']['miss_px'] < 3
    assert 0 < r['boundary_launch']['meeting_time_offset_s'] < .04


@pytest.mark.parametrize('fault', ['camera_cut', 'identity_cut', 'late_identity_cut',
    'unobserved_before', 'unobserved_contact', 'unobserved_after', 'unobserved_late',
    'changed_incoming', 'no_players', 'no_wrist', 'weak_player', 'ambiguous_player',
    'player_conflict', 'no_hit', 'duplicate_hit', 'weak_hit', 'nan_confidence',
    'interior_contact', 'wrong_contact_time', 'wrong_outgoing_segment', 'unordered_frames'])
def test_current_missing_or_conflicting_evidence_withholds_speed(fault):
    c = case(); t = c['track']; h = 30
    event = next(e for e in c['events'] if e['frame'] == h and e['type'] == 'hit')
    if fault == 'camera_cut': t['break_frames'] = [h+1]
    if fault == 'identity_cut': t['identity_break_frames'] = [h+1]
    if fault == 'late_identity_cut': t['identity_break_frames'] = [h+10]
    if fault == 'unobserved_before': t['accepted'][h-2] = False
    if fault == 'unobserved_contact': t['accepted'][h] = False
    if fault == 'unobserved_after': t['accepted'][h+2] = False
    if fault == 'unobserved_late': t['accepted'][h+10] = False
    if fault == 'changed_incoming': t['points_raw'][h-3][0] += 100
    if fault == 'no_players': c['players'] = {}
    if fault == 'no_wrist':
        for ps in c['players'].values():
            for p in ps: p.pop('kps', None)
    if fault == 'weak_player':
        for ps in c['players'].values():
            for p in ps: p['conf'] = .1
    if fault == 'ambiguous_player':
        for ps in c['players'].values():
            ps.extend([{**deepcopy(p), 'pid': p.get('pid', 'unknown')+'_other'} for p in ps])
    if fault == 'player_conflict': event['player_id'] = 'far_a'
    if fault == 'no_hit': c['events'].remove(event)
    if fault == 'duplicate_hit': c['events'].append(deepcopy(event))
    if fault == 'weak_hit': event['confidence'] = .59
    if fault == 'nan_confidence': event['confidence'] = float('nan')
    if fault == 'interior_contact': c['events'].append(dict(frame=h-3, type='floor_bounce'))
    if fault == 'wrong_contact_time': c['selection']['contact_time_s'] += .04
    if fault == 'wrong_outgoing_segment': c['selection']['frames'] = [h-1]+c['selection']['frames']
    if fault == 'unordered_frames': c['selection']['frames'][1] = c['selection']['frames'][0]
    r = check(c)
    assert r['speed_kmh'] is None and r['candidate_kmh'] == c['result']['speed_kmh']
    assert r['boundary_launch']['reason'] is not None


def test_displaced_fit_is_rejected_instead_of_refitted_to_contact():
    c = case(); c['result']['p0'][0] += 3
    r = check(c)
    assert r['reason'] == 'inconsistent_boundary_launch' and r['speed_kmh'] is None
    assert r['p0'] == c['result']['p0']


def test_closeness_at_different_times_is_not_continuity(monkeypatch):
    import courtlens.pipeline.boundary_launch as module
    c = case(); t = np.asarray(c['track']['timestamps_s']); h = 30
    fs = np.arange(h-5,h); dt = t[fs]-t[h]
    coef = np.linalg.lstsq(np.column_stack([np.ones(5),dt,dt*dt]),
        np.asarray(c['track']['points_raw'])[fs], rcond=None)[0]
    dt = np.linspace(0,.04,17)
    incoming = np.column_stack([np.ones(17),dt,dt*dt])@coef
    # Identical spatial point sets, deliberately wrong temporal correspondence.
    monkeypatch.setattr(module.cv2, 'projectPoints', lambda *a, **kw:
        (np.roll(incoming,8,axis=0).reshape(-1,1,2),None))
    assert check(c)['reason'] == 'inconsistent_boundary_launch'


def test_rejected_physics_and_nonboundary_fits_are_not_rescued_or_changed():
    c = case(1); assert check(c) == c['result']
    c = case(); c['track']['segments'] = [[0,80]]
    assert check(c) == c['result']


def test_clock_translation_and_half_resolution_keep_the_check():
    c = case(); expected = check(c)['boundary_launch']['miss_px']
    c['track']['timestamps_s'] = [t+10000 for t in c['track']['timestamps_s']]
    c['selection']['contact_time_s'] += 10000
    assert check(c)['boundary_launch']['miss_px'] == pytest.approx(expected,abs=1e-6)
    c['track']['width'] /= 2; c['track']['height'] /= 2
    for key in ['points', 'points_raw']:
        c['track'][key] = [None if p is None else [v/2 for v in p] for p in c['track'][key]]
    for ps in c['players'].values():
        for p in ps:
            p['box'] = [v/2 for v in p['box']]
            for kp in p.get('kps', []): kp[0] /= 2; kp[1] /= 2
    k = np.asarray(c['calibration']['camera_matrix']); k[:2] /= 2
    c['calibration']['camera_matrix'] = k.tolist()
    assert check(c)['boundary_launch']['miss_px'] == pytest.approx(expected/2,abs=1e-6)


def test_every_actual_suffix_fit_runs_the_boundary_check():
    c = case(); e = next(e for e in c['events'] if e['frame']==30 and e['type']=='hit')
    result = fit_with_boundary_context(c['track'], c['selection'], e, c['events'],
        c['players'], c['stride'], c['calibration'], get_spec('padel'))
    r = result['result']; assert r['boundary_launch']['checked']
    assert r['launch_stability']['status'] == 'stable'
    assert len(r['launch_stability']['alternatives']) == 2
    assert all(a['boundary_launch']['checked'] and a['boundary_launch']['reason'] is None
               for a in r['launch_stability']['alternatives'])
