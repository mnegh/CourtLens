"""Observed racket reversals and source-reviewed identity-switch controls."""
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtlens.pipeline.boundary_hits import recover_boundary_hits


def cases():
    rows = json.loads((Path(__file__).parent/'fixtures/amateur_boundary_hits.json').read_text())
    for row in rows:
        row['players'] = {int(k): v for k, v in row['players'].items()}
    return rows


class RecordedModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.booster = self

    def predict(self, features, **kwargs):
        return np.asarray([next(p['probabilities'] for p in self.predictions
            if np.allclose(p['features'], f, rtol=1e-6, atol=1e-8)) for f in features])


def model(probabilities):
    return SimpleNamespace(booster=SimpleNamespace(predict=lambda f, **kw:
        np.tile(probabilities, (len(f), 1))))


def apply(c, classifier=None):
    return recover_boundary_hits(c['events'], c['track'], c['players'], c['stride'],
        classifier or RecordedModel(c['predictions']))


@pytest.mark.parametrize('case', cases(), ids=lambda c: str(c['source_frame']))
def test_source_reviewed_windows(case):
    original = deepcopy(case)
    hits, audit = apply(case)
    assert [e['frame'] for e in hits] == case['expected_frames']
    assert case == original
    for hit, row in zip(hits, audit):
        assert hit['confidence'] == row['probabilities'][1]
        assert row['source'] == 'inferred'
        assert row['evidence']['angle'] >= 30


@pytest.mark.parametrize('fault', ['camera_cut', 'identity_cut', 'unobserved_contact',
    'unobserved_before', 'unobserved_after', 'null_contact', 'nan_pixel', 'no_raw',
    'no_segments', 'empty_segments', 'one_segment', 'segment_gap', 'irregular_clock',
    'no_players', 'weak_player', 'ambiguous_player', 'no_wrist', 'interior_contact',
    'existing_hit', 'manual_contact', 'unscored_contact', 'invalid_width'])
@pytest.mark.parametrize('index', [0, 1])
def test_withdrawn_or_conflicting_evidence_vetoes_hit(fault, index):
    c = cases()[index]; t = c['track']; h = 30
    if fault == 'camera_cut': t['break_frames'] = [h+1]
    if fault == 'identity_cut': t['identity_break_frames'] = [h+1]
    if fault == 'unobserved_contact': t['accepted'][h] = False
    if fault == 'unobserved_before': t['accepted'][h-2] = False
    if fault == 'unobserved_after': t['accepted'][h+2] = False
    if fault == 'null_contact': t['points_raw'][h] = None
    if fault == 'nan_pixel': t['points_raw'][h+2][0] = float('nan')
    if fault == 'no_raw': t.pop('points_raw')
    if fault == 'no_segments': t.pop('segments')
    if fault == 'empty_segments': t['segments'] = []
    if fault == 'one_segment': t['segments'] = [[0, 60]]
    if fault == 'segment_gap': t['segments'][1][0] += 1
    if fault == 'irregular_clock': t['timestamps_s'][h] += .001
    if fault == 'no_players': c['players'] = {}
    if fault == 'weak_player':
        for players in c['players'].values():
            for player in players: player['conf'] = .1
    if fault == 'no_wrist':
        for players in c['players'].values():
            for player in players: player.pop('kps', None)
    if fault == 'ambiguous_player':
        for players in c['players'].values():
            players.extend([{**deepcopy(p), 'pid': p.get('pid', 'unknown')+'_other'} for p in players])
    if fault == 'interior_contact': c['events'].append(dict(frame=h-4, type='floor_bounce'))
    if fault == 'existing_hit': c['events'].append(dict(frame=h+1, type='hit', confidence=.8))
    if fault == 'manual_contact': c['events'].append(dict(frame=h, type='floor_bounce', source='manual'))
    if fault == 'unscored_contact': c['events'].append(dict(frame=h-1, type='wall_bounce'))
    if fault == 'invalid_width': t['width'] = float('nan')
    assert apply(c, model([0, 1, 0, 0])) == ([], [])


@pytest.mark.parametrize('probs', [[.5,.5,0,0], [0,0,1,0], [0,float('nan'),0,0],
    [-.1,1.1,0,0], [0,2,0,0], [0,.9,0,0]])
def test_geometry_cannot_invent_model_confidence(probs):
    assert apply(cases()[0], model(probs)) == ([], [])


def test_floor_at_branch_endpoint_is_allowed_but_interior_floor_is_not():
    c = cases()[1]
    assert any(e['frame'] == 22 and e['type'] == 'floor_bounce' for e in c['events'])
    assert apply(c)[0][0]['frame'] == 30
    next(e for e in c['events'] if e['frame'] == 22)['frame'] += 1
    assert not apply(c)[0]


def test_time_origin_and_resolution_do_not_change_decision():
    c = cases()[0]; expected = apply(c)[0]
    c['track']['timestamps_s'] = [t+10000 for t in c['track']['timestamps_s']]
    assert apply(c)[0] == expected
    c['track']['width'] /= 2; c['track']['height'] /= 2
    for key in ['points', 'points_raw']:
        c['track'][key] = [None if p is None else [x/2 for x in p] for p in c['track'][key]]
    for players in c['players'].values():
        for player in players:
            player['box'] = [x/2 for x in player['box']]
            for kp in player.get('kps', []): kp[0] /= 2; kp[1] /= 2
    assert apply(c)[0] == expected


def test_invalid_clock_raises_and_missing_model_abstains():
    c = cases()[0]
    assert recover_boundary_hits(c['events'], c['track'], c['players'], c['stride'], None) == ([], [])
    c['track']['timestamps_s'][1] = c['track']['timestamps_s'][0]
    with pytest.raises(ValueError, match='increase strictly'): apply(c)


def test_experiment_is_opt_in():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_boundary_hits'].default is False
