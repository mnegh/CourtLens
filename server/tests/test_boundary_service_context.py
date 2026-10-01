"""Raw service-feed observations can support context without repairing tracks."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.boundary_service_context import boundary_services


def case(index):
    c = json.loads((Path(__file__).parent/'fixtures/amateur_boundary_service_context.json').read_text())[index]
    c['players'] = {int(k): v for k, v in c['players'].items()}
    return c


def apply(c):
    return boundary_services(c['events'], c['track'], c['raw_candidates'],
                             c['players'], c['stride'], c['proposals'], 10, 3)


@pytest.mark.parametrize('index', [0, 1])
def test_actual_raw_feed_and_boundary_contact_support_a_service(index):
    c = case(index); before = deepcopy(c); rows = apply(c)
    assert c == before
    assert len(rows) == 1 and rows[0]['frame'] == 30
    r = rows[0]
    assert r['drop_interval'][0] == [21, 20][index]
    assert len(r['release_frames']) >= 2 and len(r['descending_frames']) == 4
    assert r['feed_bounce_frame'] is None and not r['tracking_modified']
    for obs in r['raw_candidate_observations']:
        assert obs['xy']+[obs['confidence']] in c['raw_candidates'][obs['frame']]


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('fault', ['no_raw', 'empty_raw', 'ambiguous_raw', 'weak_raw',
    'no_track_raw', 'no_segments', 'no_proposal', 'unsupported_proposal', 'camera_cut',
    'identity_cut', 'irregular_clock', 'no_release', 'missing_descent', 'missing_contact',
    'missing_departure', 'no_hit', 'manual_hit', 'duplicate_hit', 'wrong_player',
    'changed_contact', 'no_players', 'near_net'])
def test_missing_or_conflicting_preparation_and_contact_evidence_abstains(index, fault):
    c = case(index); t = c['track']; h = 30
    event = next(e for e in c['events'] if e['frame'] == h)
    if fault == 'no_raw': c['raw_candidates'] = None
    if fault == 'empty_raw': c['raw_candidates'] = [[] for _ in c['raw_candidates']]
    if fault == 'ambiguous_raw':
        c['raw_candidates'] = [cs + [[v[0]+.1, v[1], v[2]] for v in cs] for cs in c['raw_candidates']]
    if fault == 'weak_raw':
        c['raw_candidates'] = [[[v[0], v[1], .59] for v in cs] for cs in c['raw_candidates']]
    if fault == 'no_track_raw': t.pop('points_raw')
    if fault == 'no_segments': t['segments'] = []
    if fault == 'no_proposal': c['proposals'] = []
    if fault == 'unsupported_proposal': c['proposals'][0]['evidence'].pop('service_acceleration')
    if fault == 'camera_cut': t['break_frames'] = [h-15]
    if fault == 'identity_cut': t['identity_break_frames'] = [h+1]
    if fault == 'irregular_clock': t['timestamps_s'][h-15] += .001
    if fault == 'no_release':
        for f in range(h-30, h-14):
            c['raw_candidates'][f] = []; t['accepted'][f] = False
    if fault == 'missing_descent': c['raw_candidates'][[19, 18][index]] = []
    if fault == 'missing_contact': t['accepted'][h] = False
    if fault == 'missing_departure': t['accepted'][h+7] = t['accepted'][h+8] = t['accepted'][h+9] = False
    if fault == 'no_hit': c['events'].remove(event)
    if fault == 'manual_hit': event['source'] = 'manual'
    if fault == 'duplicate_hit': c['events'].append(deepcopy(event))
    if fault == 'wrong_player': event['player_id'] = 'far_a'
    if fault == 'changed_contact': t['points_raw'][h][0] += 100
    if fault == 'no_players': c['players'] = {}
    if fault == 'near_net':
        for ps in c['players'].values():
            for p in ps: p['feet_court'] = [5, 10]
    assert apply(c) == []


def test_context_rechecks_the_contact_instead_of_trusting_stale_proposal():
    c = case(0)
    c['track']['points_raw'][28][0] += 100
    assert apply(c) == []
