from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.service_return_observations import recover_service_return_observations


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_service_return_observations.json').read_text())['cases']


def recover(c, sport='padel'):
    return recover_service_return_observations(c['events'],c['track'],c['raw_candidates'],
        {int(k):v for k,v in c['players'].items()},c['stride'],get_spec(sport),c['case'],c['proposals'])


@pytest.mark.parametrize('c',cases(),ids=lambda c:str(c['source_frame']))
def test_real_service_returns_and_wrong_ball_control(c):
    original=deepcopy(c);rows=recover(c)
    assert c==original
    assert [r['frame'] for r in rows]==c['expected_frames']
    for row in rows:
        views=next(r['views'] for r in c['case']['predictions'] if r['frame']==row['frame'])
        assert row['xy']==next(v['crop'][0][:2] for v in views if v['position']==1)
        assert not c['track']['accepted'][row['frame']]
        assert len(row['anchor_frames'])>=5


@pytest.mark.parametrize('fault',[
    'missing_receiver','unknown_receiver','ambiguous_receiver','bad_player_confidence',
    'outside_player','missing_service_feed','changed_serve','manual_floor','manual_contact',
    'duplicate_service','duplicate_floor','camera_cut','identity_cut','no_identity',
    'wrong_crop','duplicate_prediction','wrong_temporal_position','nonfinite_candidate',
    'bad_candidate_score','original_disagreement','nonfinite_original','insufficient_anchors','irregular_clock',
])
def test_changed_evidence_prevents_recovery(fault):
    c=cases()[-1];t=c['track'];f=c['case']['gap_frame'];h=c['case']['serve_frame']
    if fault in ['missing_receiver','unknown_receiver','ambiguous_receiver','bad_player_confidence','outside_player']:
        for frame,ps in c['players'].items():
            if int(frame)<f:continue
            receiver=next((p for p in ps if p.get('pid')=='far_b'),None)
            if receiver is None:continue
            if fault=='missing_receiver':ps.remove(receiver)
            if fault=='unknown_receiver':receiver['pid']=None
            if fault=='bad_player_confidence':receiver['conf']=float('nan')
            if fault=='outside_player':receiver['feet_court'][0]=11
            if fault=='ambiguous_receiver':
                other=next(p for p in ps if p.get('pid') is None)
                other.update(deepcopy(receiver));other['pid']=None
    if fault=='missing_service_feed':c['raw_candidates']=None
    if fault=='changed_serve':t['points_raw'][h][0]+=100
    if fault=='manual_floor':next(e for e in c['events'] if e['frame']==f)['source']='manual'
    if fault=='manual_contact':next(e for e in c['events'] if e['frame']==f+5)['source']='confirmed'
    if fault.startswith('duplicate_') and fault!='duplicate_prediction':
        frame=h if fault=='duplicate_service' else f
        c['events'].append(deepcopy(next(e for e in c['events'] if e['frame']==frame)))
    if fault=='camera_cut':t['break_frames']=[f+1]
    if fault=='identity_cut':t['identity_break_frames']=[f+1]
    if fault=='no_identity':t['segments']=[]
    if fault=='wrong_crop':c['case']['crop'][0]+=1
    if fault=='duplicate_prediction':c['case']['predictions'].append(deepcopy(c['case']['predictions'][0]))
    if fault in ['wrong_temporal_position','nonfinite_candidate','bad_candidate_score']:
        for pred in c['case']['predictions']:
            for v in pred['views']:
                if fault=='wrong_temporal_position':v['window_start']+=1
                elif v['crop']:
                    v['crop'][0][0 if fault=='nonfinite_candidate' else 2]=float('nan') if fault=='nonfinite_candidate' else 1.1
    if fault=='original_disagreement':t['points_raw'][f+2][0]+=20
    if fault=='nonfinite_original':t['points_raw'][f+2][0]=float('nan')
    if fault=='insufficient_anchors':t['accepted'][f+2]=False
    if fault=='irregular_clock':t['timestamps_s'][f+2]+=.01
    assert not recover(c)


def test_no_tennis_recovery():
    assert not recover(cases()[-1],'tennis')


def test_fitted_positions_are_not_used_as_observations():
    c=cases()[-1];expected=recover(c)
    for f,ok in enumerate(c['track']['accepted']):
        if not ok:c['track']['points_raw'][f]=[123456.,-123456.]
    assert recover(c)==expected


def test_reflection_and_noisy_outgoing_branch_stay_unobserved():
    c=cases()[-1];frames={r['frame']+c['offset'] for r in recover(c)}
    assert frames=={23839,23844}
    assert not frames & {23845,23846}
