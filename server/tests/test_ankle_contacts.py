"""Source-window recovery, ambiguous evidence and untouched control paths."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from courtlens.pipeline.ankle_contacts import propose_ankle_contacts, recover_ankle_contact
from courtlens.pipeline.launch_crop_recovery import launch_crop

FIXTURE = Path(__file__).parent/'fixtures/amateur_ankle_contacts.json'


def case(index=0):
    c = json.loads(FIXTURE.read_text())[index]
    c['players'] = {int(g):p for g,p in c['players'].items()}
    return c


def recover(c):
    return recover_ankle_contact(c['track'],c['events'],c['players'],c['stride'],c['case'])


def propose(c):
    return propose_ankle_contacts(c['track'],c['events'],c['players'],c['stride'])


def test_actual_centroids_recover_two_branches_without_inventing_gap_or_contact():
    c = case(); before = deepcopy(c); r = recover(c); offset = c['source_start']
    assert c == before
    assert [v['frame']+offset for v in r['recovered']] == list(range(324,331))+list(range(332,335))
    assert [f+offset for f in r['masked_observed_frames']] == [331]+list(range(336,342))
    assert [f+offset for f in r['missing_frames']] == [331]+list(range(335,342))
    assert [[a+offset,b+offset] for a,b in r['new_spans']] == [[308,323],[324,334]]
    assert len(r['gap_bridges']) == 1 and r['gap_bridges'][0]['elapsed_s'] == pytest.approx(.08)
    for row in r['recovered']:
        middle = next(v for v in row['temporal_views'] if v['position']==1)
        assert row['xy'] == middle['crop'][0][:2]
    assert sum(not r['previous_observed'] for r in r['recovered']) == 3


@pytest.mark.parametrize('index',range(1,9))
def test_other_source_ankle_windows_do_not_supply_a_separate_ball(index):
    c = case(index)
    assert propose(c) and recover(c) is None


@pytest.mark.parametrize('fault',['no_raw','no_segments','empty_segments','no_pose',
    'weak_pose','weak_ankle','missing_pid','nan_ankle','nan_box','missing_sample',
    'camera_cut','identity_cut','future_cut','duplicate_event','manual_hit','missing_hit',
    'competing_player','long_clock','static_ankle'])
def test_independent_ankle_and_contact_evidence_is_required(fault):
    c = case(); t = c['track']; h = c['case']['gap_frame']
    event = next(e for e in c['events'] if e['frame']==h)
    if fault=='no_raw':t.pop('points_raw')
    if fault=='no_segments':t.pop('segments')
    if fault=='empty_segments':t['segments']=[]
    if fault=='no_pose':c['players']={}
    if fault=='missing_sample':t['accepted'][h+1]=False
    if fault=='camera_cut':t['break_frames']=[h]
    if fault=='identity_cut':t['identity_break_frames']=[h]
    if fault=='future_cut':t['break_frames']=[c['case']['last_frame']+1]
    if fault=='duplicate_event':c['events'].append(deepcopy(event))
    if fault=='manual_hit':event['source']='manual'
    if fault=='missing_hit':c['events'].remove(event)
    if fault=='long_clock':t['timestamps_s']=[v*5 for v in t['timestamps_s']]
    for ps in c['players'].values():
        for p in ps:
            if fault=='weak_pose':p['conf']=.1
            if fault=='missing_pid':p.pop('pid',None)
            if fault=='nan_box':p['box'][3]=float('nan')
            for k in p.get('kps',[])[15:17]:
                if fault=='weak_ankle':k[2]=.1
                if fault=='nan_ankle':k[0]=float('nan')
                if fault=='static_ankle':k[:2]=[753,540]
        if fault=='competing_player':ps.extend({**deepcopy(p),'pid':'other_'+p['pid']} for p in list(ps) if p.get('pid'))
    assert propose(c)==[] and recover(c) is None


@pytest.mark.parametrize('fault',['weak_crop','missing_view','duplicate_view','misaligned_view',
    'wrong_crop','wrong_start','wrong_end','truncated_probe','duplicate_frame','stale_proposal',
    'nan_crop','invalid_score','competing_blob','static_alternative','ankle_alternative',
    'interior_contact','manual_tail'])
def test_missing_or_conflicting_crop_evidence_prevents_recovery(fault):
    c = case(); probe=c['case']; h=probe['gap_frame']
    sample=next(r for r in probe['predictions'] if r['frame']==h)
    if fault=='weak_crop':sample['views'][0]['crop'][0][2]=.49
    if fault=='missing_view':sample['views'].pop()
    if fault=='duplicate_view':sample['views'][0]=deepcopy(sample['views'][1])
    if fault=='misaligned_view':sample['views'][0]['window_start']+=1
    if fault=='wrong_crop':probe['crop'][0]+=1
    if fault=='wrong_start':probe['first_frame']+=1
    if fault=='wrong_end':probe['last_frame']-=1
    if fault=='truncated_probe':probe['predictions'].pop()
    if fault=='duplicate_frame':probe['predictions'].append(deepcopy(sample))
    if fault=='stale_proposal':probe['proposal']['relative_spread']+=.01
    if fault=='nan_crop':sample['views'][0]['crop'][0][0]=float('nan')
    if fault=='invalid_score':sample['views'][0]['crop'][0][2]=2
    if fault=='competing_blob':sample['views'][0]['crop'].append([900,500,.8])
    if fault in ['static_alternative','ankle_alternative']:
        for r in probe['predictions']:
            xy=[811,485] if fault=='static_alternative' else c['track']['points_raw'][r['frame']]
            for v in r['views']:v['crop']=[xy[:]+[.9]] if xy else []
    if fault=='interior_contact':c['events'].append(dict(frame=h+2,type='floor_bounce',source='auto'))
    if fault=='manual_tail':c['events'].append(dict(frame=h+10,type='hit',source='manual'))
    assert recover(c) is None


def test_displaced_secondary_run_is_not_connected_or_filled():
    c=case(); offset=c['source_start']
    for row in c['case']['predictions']:
        if 332 <= row['frame']+offset <= 334:
            for v in row['views']:
                if v['crop']:v['crop'][0][0]+=40
    r=recover(c)
    assert [p['frame']+offset for p in r['recovered']]==list(range(324,331))
    assert r['gap_bridges']==[]


def test_an_unverified_tail_observation_is_preserved_in_its_own_span():
    c=case(); f=341-c['source_start']; c['track']['points_raw'][f]=[900,420]
    r=recover(c)
    assert r is not None and f not in r['missing_frames']
    assert r['new_spans'][-1]==[f,f]


def test_clock_origin_and_image_scale_do_not_choose_different_ball_frames():
    c=case(); frames=[r['frame'] for r in recover(c)['recovered']]
    c['track']['timestamps_s']=[t+10000 for t in c['track']['timestamps_s']]
    assert [r['frame'] for r in recover(c)['recovered']]==frames
    for k in ['width','height']:c['track'][k]/=2
    for k in ['points','points_raw']:c['track'][k]=[None if p is None else [v/2 for v in p] for p in c['track'][k]]
    for ps in c['players'].values():
        for p in ps:
            p['box']=[v/2 for v in p['box']]
            for kp in p.get('kps',[]):kp[:2]=[v/2 for v in kp[:2]]
    for row in c['case']['predictions']:
        for view in row['views']:
            for mode in ['full','crop']:
                for point in view[mode]:point[:2]=[v/2 for v in point[:2]]
    c['case']['crop']=launch_crop(c['track'],c['case']['gap_frame'])
    c['case']['proposal']=next(p for p in propose(c) if p['gap_frame']==c['case']['gap_frame'])
    assert [r['frame'] for r in recover(c)['recovered']]==frames


