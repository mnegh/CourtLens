from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.receiver_departure_observations import (
    recover_receiver_departures, supported_crop_candidates,
)


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_receiver_departure_observations.json').read_text())['cases']


def recover(c, sport='padel'):
    return recover_receiver_departures(c['events'],c['track'],c['raw_candidates'],
        {int(k):v for k,v in c['players'].items()},c['stride'],get_spec(sport),c['case'],c['proposals'])


@pytest.mark.parametrize('c',cases(),ids=lambda c:str(c['source_frame']))
def test_source_departure_and_controls(c):
    original=deepcopy(c);rows=recover(c)
    assert c==original
    assert sorted({r['frame'] for row in rows for r in row['recovered']})==c['expected_frames']
    if rows:
        assert len(rows)==1
        assert rows[0]['contact_candidate_frame']+c['offset']==23855
        assert rows[0]['recovered'][0]['ranks']=={'0':0,'1':1,'2':0}
        for row in rows[0]['recovered']:
            pred=next(p for p in c['case']['predictions'] if p['frame']==row['frame'])
            middle=next(v for v in pred['views'] if v['position']==1)
            assert row['xy']==middle['crop'][row['ranks']['1']][:2]


@pytest.mark.parametrize('fault',[
    'missing_receiver','unknown_receiver','wrong_half','competing_player','weak_receiver',
    'camera_cut','identity_cut','no_identity','missing_feed','missing_contact_observation',
    'missing_tail_anchor','changed_tail_anchor','changed_incoming','manual_contact',
    'wrong_crop','wrong_window','duplicate_predictions','irregular_clock','nonfinite_prefix',
    'insufficient_temporal_support','only_top_candidates','ambiguous_supported_candidate',
])
def test_changed_evidence_prevents_recovery(fault):
    c=cases()[-1];h=23855-c['offset'];t=c['track'];f=c['case']['gap_frame']
    if fault in ['missing_receiver','unknown_receiver','wrong_half','competing_player','weak_receiver']:
        for frame,ps in c['players'].items():
            if int(frame)<f:continue
            receiver=next((p for p in ps if p.get('pid')=='far_b'),None)
            if receiver is None:continue
            if fault=='missing_receiver':ps.remove(receiver)
            if fault=='unknown_receiver':receiver['pid']=None
            if fault=='wrong_half':receiver['feet_court'][1]=3
            if fault=='weak_receiver':receiver['conf']=.4
            if fault=='competing_player':
                other=next(p for p in ps if p.get('pid') is None)
                other.update(deepcopy(receiver));other['pid']='other'
    if fault=='camera_cut':t['break_frames']=[h+1]
    if fault=='identity_cut':t['identity_break_frames']=[h+1]
    if fault=='no_identity':t['segments']=[]
    if fault=='missing_feed':c['raw_candidates']=None
    if fault=='missing_contact_observation':t['accepted'][h]=False
    if fault=='missing_tail_anchor':t['accepted'][h+6]=False
    if fault=='changed_tail_anchor':t['points_raw'][h+6][0]+=30
    if fault=='changed_incoming':t['points_raw'][h-2][0]+=30
    if fault=='manual_contact':c['events'].append(dict(frame=h,type='hit',source='confirmed'))
    if fault=='wrong_crop':c['case']['crop'][0]+=1
    if fault=='wrong_window':c['case']['last_frame']+=1
    if fault=='duplicate_predictions':c['case']['predictions'].append(deepcopy(c['case']['predictions'][0]))
    if fault=='irregular_clock':t['timestamps_s'][h+6]+=.01
    if fault=='nonfinite_prefix':t['points_raw'][h+1][0]=float('nan')
    for pred in c['case']['predictions']:
        if fault=='only_top_candidates':
            for v in pred['views']:v['crop']=v['crop'][:1]
        if pred['frame']!=h+1:continue
        if fault=='insufficient_temporal_support':pred['views'][0]['crop']=[]
        if fault=='ambiguous_supported_candidate':
            for v in pred['views']:
                actual=min(v['crop'],key=lambda c:abs(c[1]-440))
                v['crop'].append([actual[0]+1,actual[1],.9])
    assert not recover(c)


def test_no_tennis_recovery():
    assert not recover(cases()[-1],'tennis')


def test_candidate_rank_does_not_override_temporal_support():
    c=cases()[-1];f=23856-c['offset']
    pred=next(r for r in c['case']['predictions'] if r['frame']==f)
    candidates=supported_crop_candidates(f,pred['views'],c['case']['crop'],1)
    assert len(candidates)==1 and candidates[0]['ranks']['1']==1
    assert abs(candidates[0]['xy'][1]-440)<1


@pytest.mark.parametrize('fault',['nonfinite','bad_score','wrong_clock','duplicate_position','pairwise_disagreement'])
def test_invalid_candidate_support_is_rejected(fault):
    views=[dict(position=i,window_start=10-i,crop=[[100.,100.,.8]]) for i in range(3)]
    if fault=='nonfinite':views[0]['crop'][0][0]=float('nan')
    if fault=='bad_score':views[0]['crop'][0][2]=1.1
    if fault=='wrong_clock':views[0]['window_start']+=1
    if fault=='duplicate_position':views[0]['position']=1
    if fault=='pairwise_disagreement':
        views[0]['crop'][0][0]=96.;views[2]['crop'][0][0]=104.
    assert supported_crop_candidates(10,views,[0,0,200,200],1)==[]
