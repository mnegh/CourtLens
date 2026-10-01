"""Real receiving contact, launch controls, and conflicting detector evidence."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.contact_observation_recovery import (
    propose_contact_observations, recover_contact_observations)


def case(index=2):
    data = json.loads((Path(__file__).parent/'fixtures/amateur_contact_crop_recovery.json').read_text())
    row = data['cases'][index]
    event = next(e for e in row['events'] if e['type'] == 'hit' and e['frame'] == 12)
    players = {int(f): ps for f, ps in row['players'].items()}
    return row, event, players


def recover(row, event, players):
    return recover_contact_observations(row['track'], event, row['events'], players,
                                        row['stride'], row['raw'], row['case'])


@pytest.mark.parametrize('index', range(7))
def test_real_contact_and_six_controls_use_actual_observations_without_mutation(index):
    row, event, players = case(index)
    original = deepcopy((row, event, players))
    proposal = propose_contact_observations(row['track'], event, row['events'], players, row['stride'])
    audit = recover(row, event, players)
    assert [p['frame'] for p in proposal] == ([13] if index == 2 else [])
    assert [r['frame'] for r in audit] == ([13] if index == 2 else [])
    if audit:
        r = audit[0]
        assert r['xy'] == pytest.approx([1174.2313, 578.3207], abs=.001)
        middle = next(v for p in row['case']['predictions'] if p['frame'] == 13
                      for v in p['views'] if v['position'] == 1)
        assert r['xy'] == middle['crop'][0][:2]
        assert set(r['supporting_temporal_positions']) == {1, 2}
        assert r['original_candidates']
        assert all(r['candidate_errors_px'][i] <= .5*r['proposal']['errors_px'][i] for i in range(4))
    assert (row, event, players) == original


@pytest.mark.parametrize('failure', [
    'missing_raw', 'missing_segments', 'unobserved_contact', 'unobserved_support',
    'identity_cut', 'camera_cut', 'competing_contact', 'manual_event',
    'missing_player', 'weak_pose', 'duplicate_player', 'competing_player',
    'distant_pose', 'invalid_pose_box', 'nonfinite_point', 'bad_incoming_arc',
    'bad_outgoing_arc', 'wrong_crop', 'duplicate_frame', 'missing_view',
    'wrong_temporal_alignment', 'duplicate_position', 'weak_middle',
    'only_one_view', 'nonfinite_candidate', 'third_view_supports_old',
    'third_view_competes', 'no_original_candidate', 'weak_original_candidate',
    'wrong_original_frame', 'wrong_contact', 'wrong_candidate'])
def test_missing_or_conflicting_evidence_prevents_recovery(failure):
    row, event, players = case(); t = row['track']; frame = 13
    target = next(p for p in row['case']['predictions'] if p['frame'] == frame)
    if failure == 'missing_raw':
        t.pop('points_raw')
    elif failure == 'missing_segments':
        t['segments'] = []
    elif failure.startswith('unobserved_'):
        t['accepted'][frame if failure == 'unobserved_contact' else frame-3] = False
    elif failure in ('identity_cut', 'camera_cut'):
        t['identity_break_frames' if failure == 'identity_cut' else 'break_frames'] = [frame]
    elif failure == 'competing_contact':
        row['events'].append(dict(frame=frame+3, type='floor_bounce', source='auto'))
    elif failure == 'manual_event':
        event['source'] = 'manual'
    elif failure == 'missing_player':
        event['player_id'] = None
    elif failure in ('weak_pose', 'duplicate_player', 'competing_player', 'invalid_pose_box'):
        for ps in players.values():
            p = next((p for p in ps if p.get('pid') == event['player_id']), None)
            if p is None:
                continue
            if failure == 'weak_pose':
                p['conf'] = .69
            elif failure == 'invalid_pose_box':
                p['box'][3] = p['box'][1]
            else:
                other = deepcopy(p)
                if failure == 'competing_player':
                    other['pid'] = 'competing'
                ps.append(other)
    elif failure == 'distant_pose':
        players = {0: next(iter(players.values()))}
    elif failure == 'nonfinite_point':
        t['points_raw'][frame-3][0] = float('nan')
    elif failure in ('bad_incoming_arc', 'bad_outgoing_arc'):
        t['points_raw'][frame-3 if failure == 'bad_incoming_arc' else frame+3][0] += 30
    elif failure == 'wrong_crop':
        row['case']['crop'][0] += 1
    elif failure == 'duplicate_frame':
        row['case']['predictions'].append(deepcopy(target))
    elif failure == 'missing_view':
        target['views'].pop()
    elif failure == 'wrong_temporal_alignment':
        target['views'][0]['window_start'] += 1
    elif failure == 'duplicate_position':
        target['views'][0] = deepcopy(target['views'][1])
    elif failure in ('weak_middle', 'only_one_view'):
        target['views'][1 if failure == 'weak_middle' else 0]['crop'][0][2] = .49
    elif failure == 'nonfinite_candidate':
        target['views'][0]['crop'][0][0] = float('nan')
    elif failure == 'third_view_supports_old':
        target['views'][2]['crop'].append(t['points_raw'][frame] + [.99])
    elif failure == 'third_view_competes':
        p = target['views'][1]['crop'][0][:2]
        target['views'][2]['crop'].append([p[0]+8, p[1], .9])
    elif failure == 'no_original_candidate':
        row['raw']['candidates'][frame] = []
    elif failure == 'weak_original_candidate':
        for c in row['raw']['candidates'][frame]:
            c[2] = .29
    elif failure == 'wrong_original_frame':
        row['raw']['candidates'][frame] = row['raw']['candidates'][frame-1]
    elif failure == 'wrong_contact':
        row['case']['gap_frame'] += 1
    elif failure == 'wrong_candidate':
        for v in target['views'][:2]:
            v['crop'][0][:2] = t['points_raw'][frame][:]
    assert recover(row, event, players) == []


def test_explicit_timestamp_offset_does_not_change_local_evidence():
    row, event, players = case()
    before = recover(row, event, players)
    row['track']['timestamps_s'] = [t+31.7 for t in row['track']['timestamps_s']]
    after = recover(row, event, players)
    assert [r['frame'] for r in before] == [r['frame'] for r in after]
    assert after[0]['xy'] == before[0]['xy']
    assert np.allclose(after[0]['candidate_errors_px'], before[0]['candidate_errors_px'])
