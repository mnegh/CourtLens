"""Source-backed player timing and conservative missing-evidence controls."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.contact_player_motion import joint_racket_support, racket_support_at_time


def source(mode='crop'):
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_contact_player_motion.json').read_text())
    return {int(k): v for k, v in fixture['views'][mode].items()}, fixture['timestamps'], fixture['hypotheses']


def target(players):
    return next(p for p in players if 1 < p['feet_court'][0] < 3 and 14 < p['feet_court'][1] < 19)


def evaluate(p, ts, hs, **kwargs):
    return joint_racket_support(p, ts, hs, get_spec('padel'), **kwargs)


def test_source_all_twelve_variants_follow_same_reliable_wrist_without_mutation():
    p, ts, hs = source(); original = copy.deepcopy((p, ts, hs))
    result = evaluate(p, ts, hs)
    assert len(result['checks']) == 12
    assert result['event_type'] is None and result['metric_speed_kmh'] is None
    for c in result['checks']:
        assert c['wrist_indices'] == [10]  # The left wrist is weak at the second endpoint.
        assert .30 < c['wrist_distances_body_heights'][10] < .34
        assert c['frame_pair'] == [0, 1] and c['player_id'] is None
        assert c['wrist_endpoint_peaks'][10] == [target(p[i])['kps'][10][2] for i in (0, 1)]
        assert c['ankle_clearance_body_heights'] >= .2
    assert (p, ts, hs) == original


def test_source_full_frame_person_support_is_insufficient():
    assert evaluate(*source('full')) is None


def test_rounding_discontinuity_is_not_hidden_by_choosing_first_pose():
    p, ts, hs = source(); xy = hs[0]['variants'][0]['inferred_image_xy']
    assert racket_support_at_time(p, ts, 0, xy, get_spec('padel')) is not None
    assert racket_support_at_time(p, ts, .04, xy, get_spec('padel')) is None
    assert racket_support_at_time(p, ts, .02, xy, get_spec('padel')) is not None


@pytest.mark.parametrize('fault', ['weak_right', 'switch_wrists', 'weak_ankle', 'missing_player',
    'missing_sample', 'long_gap', 'cut', 'identity_switch', 'duplicate_identity',
    'competing_person', 'court_jump', 'low_clearance', 'one_bad_variant', 'empty_hypothesis'])
def test_unsupported_player_context_abstains(fault):
    p, ts, hs = source(); cuts = ()
    if fault == 'weak_right': target(p[1])['kps'][10][2] = .69
    elif fault == 'switch_wrists': target(p[0])['kps'][10][2] = .69
    elif fault == 'weak_ankle': target(p[1])['kps'][15][2] = .69
    elif fault == 'missing_player': p[1].remove(target(p[1]))
    elif fault == 'missing_sample': p[1] = []
    elif fault == 'long_gap': ts[1] = .121
    elif fault == 'cut': cuts = (1,)
    elif fault == 'identity_switch': target(p[0])['pid'] = 'one'; target(p[1])['pid'] = 'two'
    elif fault == 'duplicate_identity':
        for players in p.values():
            players[0]['pid'] = 'same'; players[1]['pid'] = 'same'
    elif fault == 'competing_person': p[1].append(copy.deepcopy(target(p[1])))
    elif fault == 'court_jump': target(p[1])['feet_court'][0] += 2
    elif fault == 'low_clearance':
        for players in p.values():
            for j in (15, 16): target(players)['kps'][j][1] = 450
    elif fault == 'one_bad_variant': hs[-1]['variants'][-1]['inferred_image_xy'] = [100, 100]
    elif fault == 'empty_hypothesis': hs.append({'variants': []})
    assert evaluate(p, ts, hs, break_frames=cuts) is None


def test_empty_intermediate_sample_cannot_be_skipped():
    p, ts, hs = source()
    p = {0:p[0], 1:[], 2:p[1]}
    assert evaluate(p, [0,.01,.04], hs) is None


def test_geometric_ambiguity_does_not_choose_a_favorable_pair():
    p, ts, hs = source()
    for players in p.values():
        q = target(players)
        # Replace another usable person with a duplicate target: still four,
        # but neither list order nor a wrist-distance minimum may choose one.
        players[0] = copy.deepcopy(q)
    assert evaluate(p, ts, hs) is None


def test_input_order_does_not_assign_global_id():
    p, ts, hs = source()
    p[1].reverse()
    result = evaluate(p, ts, hs)
    assert len(result['checks']) == 12
    assert all(c['player_id'] is None for c in result['checks'])


def test_native_peaks_above_one_are_not_clipped_or_rejected():
    p, ts, hs = source()
    for players in p.values(): target(players)['kps'][10][2] = 1.17
    result = evaluate(p, ts, hs)
    assert all(c['wrist_endpoint_peaks'][10] == [1.17, 1.17] for c in result['checks'])


def test_resolution_and_clock_origin_invariance():
    p, ts, hs = source(); expected = evaluate(p, ts, hs)
    for players in p.values():
        for person in players:
            person['box'] = [v/2 for v in person['box']]
            for k in person.get('kps', []): k[:2] = [v/2 for v in k[:2]]
    for h in hs:
        for v in h['variants']:
            v['time_s'] += 1000
            v['inferred_image_xy'] = [x/2 for x in v['inferred_image_xy']]
    actual = evaluate(p, [x+1000 for x in ts], hs)
    assert actual is not None
    np.testing.assert_allclose([c['wrist_distances_body_heights'][10] for c in actual['checks']],
                              [c['wrist_distances_body_heights'][10] for c in expected['checks']])


@pytest.mark.parametrize('time', [-.001, .041, float('nan')])
def test_no_extrapolation(time):
    p, ts, hs = source()
    assert racket_support_at_time(p, ts, time, hs[0]['variants'][0]['inferred_image_xy'], get_spec('padel')) is None


def test_bad_clock_is_explicit():
    p, ts, hs = source()
    with pytest.raises(ValueError, match='increase strictly'):
        evaluate(p, [0, 0], hs)
