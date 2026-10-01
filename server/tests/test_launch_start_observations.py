"""Source-backed discovery of flights whose contact observations are missing."""
import copy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.launch_start_observations import launch_start_windows


def source(index=0):
    c = json.loads((Path(__file__).parent/'fixtures/amateur_launch_starts.json').read_text())['cases'][index]
    c['pframes'] = {int(k): v for k, v in c['pframes'].items()}
    return c


def run(c):
    return launch_start_windows(c['track'], c['candidates'], c['events'],
                                c['pframes'], c['stride'], get_spec('padel'))


@pytest.mark.parametrize('index', [0, 1])
def test_source_missing_contact_still_schedules_observed_flight(index):
    c = source(index); saved = copy.deepcopy(c)
    rows = run(c)
    assert len(rows) == 1 and rows[0]['start_frame'] == c['start_frame']
    row = rows[0]
    assert not c['track']['accepted'][c['start_frame']-1]
    assert row['observed_frames'] == list(range(c['start_frame'], c['start_frame']+8))
    assert row['event_type'] is None and row['metric_speed_kmh'] is None
    assert row['source'] == 'probe_proposal' and row['player_id'] == 'far_a'
    assert row['first_frame'] < c['start_frame'] < row['last_frame']
    assert c == saved


@pytest.mark.parametrize('fault', ['missing_first', 'filled_tail', 'missing_raw',
    'raw_confidence', 'nonfinite_raw', 'outlier', 'short_identity', 'empty_identity',
    'camera_cut', 'identity_cut', 'manual_context', 'existing_contact',
    'ambiguous_player', 'anonymous_player', 'weak_person', 'weak_wrists',
    'wrong_depth', 'no_preparation_context'])
def test_unsupported_discovery_abstains(fault):
    c = source(); t = c['track']; f = c['start_frame']
    if fault == 'missing_first': t['accepted'][f] = False
    elif fault == 'filled_tail': t['accepted'][f+5] = False
    elif fault == 'missing_raw': c['candidates'][f] = []
    elif fault == 'raw_confidence':
        for candidate in c['candidates'][f]: candidate[2] = .49
    elif fault == 'nonfinite_raw':
        for candidate in c['candidates'][f]: candidate[0] = float('nan')
    elif fault == 'outlier': t['points_raw'][f+4][0] += 50
    elif fault == 'short_identity': t['segments'][-1][1] = f+6
    elif fault == 'empty_identity': t['segments'] = []
    elif fault == 'camera_cut': t['break_frames'] = [f-2]
    elif fault == 'identity_cut': t['identity_break_frames'] = [f-2]
    elif fault == 'manual_context': c['events'].append(dict(frame=f-10, type='hit', source='manual'))
    elif fault == 'existing_contact': c['events'].append(dict(frame=f+2, type='hit', source='auto'))
    elif fault == 'no_preparation_context': t['timestamps_s'] = [i/100 for i in range(len(t['points']))]
    else:
        for players in c['pframes'].values():
            p = next((p for p in players if p.get('pid') == 'far_a'), None)
            if p is None: continue
            if fault == 'ambiguous_player': players.append(copy.deepcopy(p))
            elif fault == 'anonymous_player': p.pop('pid')
            elif fault == 'weak_person': p['conf'] = .69
            elif fault == 'weak_wrists': p['kps'][9][2] = p['kps'][10][2] = .69
            elif fault == 'wrong_depth': p['feet_court'][1] = 12
    assert run(c) == []


def test_later_missing_player_does_not_become_inferred_pose_or_block_source_inspection():
    c = source(1)
    for frame in c['pframes']:
        if frame > c['start_frame']:
            c['pframes'][frame] = []
    rows = run(c)
    assert len(rows) == 1
    assert rows[0]['reason'] == 'observed_flight_start_near_unique_back_court_wrist'
    assert rows[0]['event_type'] is None


def test_native_joint_peaks_are_preserved():
    c = source()
    for players in c['pframes'].values():
        for p in players:
            for k in p.get('kps', []):
                if k[2] >= .7: k[2] = 1.17
    assert len(run(c)) == 1


def test_scaling_and_clock_origin_preserve_discovery():
    c = source(); before = run(c)[0]; t = c['track']
    t['timestamps_s'] = [100+i/t['fps'] for i in range(len(t['points']))]
    t['width'] /= 2; t['height'] /= 2
    for name in ['points', 'points_raw']:
        t[name] = [None if p is None else [x/2 for x in p] for p in t[name]]
    for candidates in c['candidates']:
        for p in candidates: p[:2] = [x/2 for x in p[:2]]
    for players in c['pframes'].values():
        for p in players:
            p['box'] = [x/2 for x in p['box']]
            for k in p.get('kps', []): k[:2] = [x/2 for x in k[:2]]
    after = run(c)[0]
    assert after['start_frame'] == before['start_frame']
    assert after['first_frame'] == before['first_frame'] == c['start_frame']-20
    assert after['reference_wrist_distances'] == pytest.approx(before['reference_wrist_distances'])


def test_constant_ball_is_not_a_launch():
    c = source(); f = c['start_frame']; xy = c['track']['points_raw'][f]
    for j in range(f, f+8):
        c['track']['points_raw'][j] = xy[:]
        c['candidates'][j] = [xy+[.9]]
    assert run(c) == []


@pytest.mark.parametrize('clock_origin', [0., 100., 1600.])
@pytest.mark.parametrize('offset', [-4, 4])
def test_contact_at_exclusion_boundary_is_independent_of_clock_origin(clock_origin, offset):
    c = source(); t = c['track']
    t['timestamps_s'] = [clock_origin+i/t['fps'] for i in range(len(t['points']))]
    c['events'].append(dict(frame=c['start_frame']+offset, type='wall_bounce', source='auto'))
    assert run(c) == []
