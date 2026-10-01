from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest

from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.pipeline.corroborated_floor import retype_corroborated_floors
from courtlens.pipeline.events import run


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_corroborated_floor_controls.json').read_text())['cases']


def apply(case):
    return retype_corroborated_floors(case['events'], case['track'], case['candidates'],
        {int(f): p for f, p in case['players'].items()}, case['stride'],
        CourtMapper(case['calibration']), get_spec('padel'))


@pytest.mark.parametrize('case', cases(), ids=lambda c: f"{c['clip_id']}_{c['source_frame']}")
def test_reviewed_floor_and_volley_controls(case):
    original = deepcopy(case)
    changes = apply(case)
    assert {k:v for k,v in case.items() if k!='events'} == {k:v for k,v in original.items() if k!='events'}
    if case['source_frame'] == 545:
        assert len(changes) == 1
        change = changes[0];f=case['frame']
        assert [r['frame'] for r in change['corroborating_candidates']] == [f-2, f-1]
        assert change['event_only_contact_bridge'] is not None
        event = next(e for e in case['events'] if e['frame']==f)
        assert event['type']=='floor_bounce' and 'player_id' not in event
        assert all(e==old for e,old in zip(case['events'],original['events']) if e['frame']!=f)
    else:
        assert not changes and case['events']==original['events']


@pytest.mark.parametrize('fault', ['manual','weak_candidate','ambiguous_candidate','nonfinite_candidate',
    'missing_candidate','camera_cut','identity_break','segment_gap','neighbor','missing_outgoing',
    'outgoing_jump','close_wrist'])
def test_missing_or_conflicting_evidence_preserves_event(fault):
    case=cases()[0];f=case['frame'];event=next(e for e in case['events'] if e['frame']==f)
    if fault=='manual':event['source']='manual'
    if fault=='weak_candidate':case['candidates'][f-2][0][2]=.59
    if fault=='ambiguous_candidate':case['candidates'][f-1].append([500.,790.,.9])
    if fault=='nonfinite_candidate':case['candidates'][f-2][0][0]=float('nan')
    if fault=='missing_candidate':case['candidates'][f-2]=[]
    if fault=='camera_cut':case['track']['break_frames']=[f+1]
    if fault=='identity_break':case['track']['identity_break_frames']=[f+1]
    if fault=='segment_gap':case['track']['segments'][1][0]=f+2
    if fault=='neighbor':case['events'].append(dict(frame=f+2,type='wall_bounce',source='auto'))
    if fault=='missing_outgoing':case['track']['accepted'][f+2]=False
    if fault=='outgoing_jump':case['track']['points_raw'][f+2][0]+=50
    if fault=='close_wrist':
        for players in case['players'].values():
            for player in players:
                if player['pid']=='near_a':player['kps'][9]=case['track']['points_raw'][f]+[.99]
    original=deepcopy(case['events'])
    assert apply(case)==[] and case['events']==original


def test_default_processing_does_not_enable_corroboration():
    assert inspect.signature(run).parameters['experimental_corroborated_floors'].default is False
