"""Source serves near rebound apexes and controls for boundary recovery."""
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtlens.pipeline.boundary_hits import recover_boundary_hits


FIXTURES = Path(__file__).parent / 'fixtures'


def cases(name='amateur_service_boundary_hits.json'):
    rows = json.loads((FIXTURES / name).read_text())
    for c in rows:
        c['players'] = {int(k): v for k, v in c['players'].items()}
    return rows


class RecordedModel:
    def __init__(self, rows):
        self.rows = rows
        self.booster = self

    def predict(self, features, **kwargs):
        return np.asarray([next(r['probabilities'] for r in self.rows
            if np.allclose(r['features'], f, rtol=1e-6, atol=1e-8)) for f in features])


def apply(c, *, enabled=True, fixed_confidence=False):
    classifier = (SimpleNamespace(booster=SimpleNamespace(predict=lambda fs, **kw:
        np.tile([0., 1., 0.], (len(fs), 1)))) if fixed_confidence
        else RecordedModel(c['predictions']))
    return recover_boundary_hits(c['events'], c['track'], c['players'], c['stride'],
                                 classifier, service_geometry=(10, 3) if enabled else None)


@pytest.mark.parametrize('index', [0, 1])
def test_source_serves_require_opt_in_and_preserve_inputs(index):
    c = cases()[index]; before = deepcopy(c)
    assert apply(c, enabled=False) == ([], [])
    hits, audit = apply(c)
    assert [h['frame'] for h in hits] == [30]
    assert audit[0]['evidence']['service_acceleration']['departure_body_heights'] > .4
    assert c == before


@pytest.mark.parametrize('case', cases('amateur_boundary_hits.json'),
                         ids=lambda c: str(c['source_frame']))
def test_previous_source_contacts_and_identity_controls_preserved(case):
    assert apply(case) == apply(case, enabled=False)


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('fault', ['camera_cut', 'identity_cut', 'unobserved_contact',
    'unobserved_before', 'unobserved_after', 'no_raw', 'no_segments', 'irregular_clock',
    'no_players', 'weak_pose', 'ambiguous_pose', 'missing_wrist', 'near_net',
    'missing_feet', 'nonfinite_feet', 'interior_contact', 'existing_manual',
    'slow_departure', 'no_rebound'])
def test_withdrawn_evidence_cannot_create_service_contact(index, fault):
    c = cases()[index]; t = c['track']; h = 30
    if fault == 'camera_cut': t['break_frames'] = [h]
    if fault == 'identity_cut': t['identity_break_frames'] = [h+1]
    if fault == 'unobserved_contact': t['accepted'][h] = False
    if fault == 'unobserved_before': t['accepted'][h-2] = False
    if fault == 'unobserved_after': t['accepted'][h+2] = False
    if fault == 'no_raw': t.pop('points_raw')
    if fault == 'no_segments': t['segments'] = []
    if fault == 'irregular_clock': t['timestamps_s'][h] += .001
    if fault == 'no_players': c['players'] = {}
    if fault == 'interior_contact': c['events'].append(dict(frame=h-4, type='floor_bounce'))
    if fault == 'existing_manual': c['events'].append(dict(frame=h, type='hit', source='manual'))
    if fault == 'slow_departure':
        origin = np.asarray(t['points_raw'][h])
        for g in range(h+1, len(t['points_raw'])):
            if t['points_raw'][g] is not None:
                t['points_raw'][g] = (origin + .2*(np.asarray(t['points_raw'][g])-origin)).tolist()
    if fault == 'no_rebound':
        for g in range(h-6, h): t['points_raw'][g][1] = t['points_raw'][h][1]
    for players in c['players'].values():
        for p in players:
            if fault == 'weak_pose': p['conf'] = .1
            if fault == 'missing_wrist': p['kps'] = []
            if fault == 'near_net': p['feet_court'] = [5, 10]
            if fault == 'missing_feet': p.pop('feet_court', None)
            if fault == 'nonfinite_feet': p['feet_court'] = [5, float('nan')]
        if fault == 'ambiguous_pose':
            players.extend([{**deepcopy(p), 'pid': p.get('pid', 'unknown')+'_other'} for p in players])
    assert apply(c, fixed_confidence=True) == ([], [])


def test_display_path_does_not_supply_contact_evidence():
    c = cases()[0]; expected = apply(c)
    c['track']['points'] = [[0., 0.]]*len(c['track']['points'])
    assert apply(c) == expected


def test_resolution_and_time_origin_preserve_contact():
    c = cases()[0]; expected = apply(c)[0]; t = c['track']
    t['width'] /= 2; t['height'] /= 2
    for key in ['points', 'points_raw']:
        t[key] = [None if p is None else [v/2 for v in p] for p in t[key]]
    t['timestamps_s'] = [v+1000 for v in t['timestamps_s']]
    for players in c['players'].values():
        for p in players:
            p['box'] = [v/2 for v in p['box']]
            for kp in p.get('kps', []): kp[:2] = [v/2 for v in kp[:2]]
    assert apply(c)[0] == expected


def test_service_boundary_recovery_is_opt_in():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_service_boundary_hits'].default is False
