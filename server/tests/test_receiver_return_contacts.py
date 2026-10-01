"""Actual receiver returns, control windows and conflicting-evidence tests."""
from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.receiver_return_contacts import refine_receiver_returns


def cases():
    path = Path(__file__).parent / 'fixtures/amateur_receiver_return_contacts.json'
    return json.loads(path.read_text())['cases']


def apply(case, *, reviewed=(), sport='padel'):
    return refine_receiver_returns(case['events'], case['track'], case['raw_candidates'],
        {int(k): v for k, v in case['players'].items()}, case['stride'], get_spec(sport),
        case['proposals'], reviewed)


def positive():
    return next(c for c in cases() if c['expected_hit'] is not None)


@pytest.mark.parametrize('case', cases(), ids=lambda c: f"{c['input_root']}_{c['source_frame']}")
def test_source_return_requires_corrected_departure(case):
    original = deepcopy(case)
    events, audit = apply(case)
    assert case == original
    if case['expected_hit'] is None:
        assert events == sorted(case['events'], key=lambda e: e['frame'])
        assert not audit
        return
    assert len(audit) == 1
    change = audit[0]
    h = case['expected_hit']
    assert change['frame'] == h and change['previous_frame'] == h - 1
    assert change['player_id'] == 'far_b'
    assert len(change['departure_walls']) == 1
    wall = change['departure_walls'][0]
    assert wall['previous_event']['frame'] == h + 4
    assert len(wall['checks']) == 2
    assert max(c['relative_velocity_jump'] for c in wall['checks']) <= .25
    assert not any(e['frame'] in [h - 1, h + 4] for e in events)
    hit = next(e for e in events if e['frame'] == h)
    assert hit['type'] == 'hit' and hit['player_id'] == 'far_b'
    assert hit['court_x'] is None and hit['court_y'] is None
    assert all(e in events for e in original['events'] if e['frame'] not in [h - 1, h + 4])


@pytest.mark.parametrize('fault', [
    'manual_target', 'confident_target', 'manual_wall', 'boosted_wall', 'floor_departure',
    'manual_approach_boundary', 'other_contact', 'duplicate_target', 'missing_eighth_observation',
    'missing_incoming', 'nonfinite_ball', 'nonfinite_raw', 'no_raw_contact', 'wrong_raw_contact',
    'irregular_clock', 'camera_cut', 'identity_cut', 'no_identity', 'missing_feed',
    'missing_receiver', 'unknown_receiver', 'weak_receiver', 'wrong_half', 'competing_receiver',
    'ankles_occluded', 'near_floor', 'wrists_occluded', 'no_approach', 'departure_reversal',
])
def test_changed_evidence_keeps_all_original_events(fault):
    c = positive(); h = c['expected_hit']; t = c['track']
    target = next(e for e in c['events'] if e['frame'] == h - 1)
    wall = next(e for e in c['events'] if e['frame'] == h + 4)
    if fault == 'manual_target': target['source'] = 'manual'
    if fault == 'confident_target': target['confidence'] = .95
    if fault == 'manual_wall': wall['source'] = 'confirmed'
    if fault == 'boosted_wall': wall['confidence'] = .75
    if fault == 'floor_departure': wall['type'] = 'floor_bounce'
    if fault == 'manual_approach_boundary':
        next(e for e in c['events'] if e['frame'] == h - 5)['source'] = 'manual'
    if fault == 'other_contact': c['events'].append(dict(frame=h + 2, type='hit', source='auto'))
    if fault == 'duplicate_target': c['events'].append(dict(target))
    if fault == 'missing_eighth_observation': t['accepted'][h + 8] = False
    if fault == 'missing_incoming': t['accepted'][h - 3] = False
    if fault == 'nonfinite_ball': t['points_raw'][h][0] = float('nan')
    if fault == 'nonfinite_raw': c['raw_candidates'][h] = [[float('nan'), 0, .9]]
    if fault == 'no_raw_contact': c['raw_candidates'][h] = []
    if fault == 'wrong_raw_contact': c['raw_candidates'][h] = [[0, 0, .99]]
    if fault == 'irregular_clock': t['timestamps_s'][h + 5] += .01
    if fault == 'camera_cut': t['break_frames'] = [h + 1]
    if fault == 'identity_cut': t['identity_break_frames'] = [h + 1]
    if fault == 'no_identity': t['segments'] = []
    if fault == 'missing_feed': c['raw_candidates'] = None
    if fault == 'departure_reversal': t['points_raw'][h + 6][0] -= 20
    for frame, players in c['players'].items():
        if int(frame) < h - 5: continue
        receiver = next((p for p in players if p.get('pid') == 'far_b'), None)
        if receiver is None: continue
        if fault == 'missing_receiver': players.remove(receiver)
        if fault == 'unknown_receiver': receiver['pid'] = None
        if fault == 'weak_receiver': receiver['conf'] = .3
        if fault == 'wrong_half': receiver['feet_court'][1] = 3
        if fault == 'competing_receiver':
            other = next(p for p in players if p.get('pid') is None)
            other.update(deepcopy(receiver)); other['pid'] = 'competing'
        if fault == 'ankles_occluded':
            for j in [15, 16]: receiver['kps'][j][2] = .2
        if fault == 'near_floor':
            for j in [15, 16]: receiver['kps'][j][1] = t['points_raw'][h][1]
        if fault == 'wrists_occluded':
            for j in [9, 10]: receiver['kps'][j][2] = .2
        if fault == 'no_approach' and int(frame) < h - 2:
            for j in [9, 10]: receiver['kps'][j][:2] = t['points_raw'][int(frame)][:]
    events, audit = apply(c)
    assert not audit
    assert events == sorted(c['events'], key=lambda e: e['frame'])


def test_reviewed_frame_protects_entire_joint_change():
    c = positive()
    for f in [c['expected_hit'] - 5, c['expected_hit'], c['expected_hit'] + 4]:
        events, audit = apply(c, reviewed=[f])
        assert not audit and events == c['events']


def test_event_order_and_clock_origin_do_not_change_decision():
    c = positive(); expected = apply(c)
    c['events'].reverse()
    c['track']['timestamps_s'] = [t + 700 for t in c['track']['timestamps_s']]
    events, audit = apply(c)
    assert events == expected[0]
    assert [(a['frame'], a['player_id']) for a in audit] == [(a['frame'], a['player_id']) for a in expected[1]]


def test_source_resolution_scaling():
    c = positive()
    for key in ['width', 'height']: c['track'][key] /= 2
    c['track']['points_raw'] = [None if xy is None else [x / 2 for x in xy] for xy in c['track']['points_raw']]
    c['raw_candidates'] = [[[x / 2, y / 2, s] for x, y, s in row] for row in c['raw_candidates']]
    for players in c['players'].values():
        for p in players:
            p['box'] = [v / 2 for v in p['box']]
            p['kps'] = [[x / 2, y / 2, s] for x, y, s in p['kps']]
    assert apply(c)[1][0]['frame'] == c['expected_hit']


def test_unsupported_sport_and_default_option():
    assert not apply(positive(), sport='tennis')[1]
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_receiver_returns'].default is False
