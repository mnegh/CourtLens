"""Corroborated alternative-ball recovery and preserved low-ball controls."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from courtlens.pipeline.ankle_reacquisition import propose_ankle_reacquisitions, recover_ankle_reacquisition
from courtlens.pipeline.launch_crop_recovery import launch_crop

FIXTURES=Path(__file__).parent/'fixtures'

def case():return json.loads((FIXTURES/'amateur_ankle_reacquisition.json').read_text())
def poses(c):return {int(g):v for g,v in c['players'].items()}
def propose(c):return propose_ankle_reacquisitions(c['track'],poses(c),c['stride'])
def recover(c):return recover_ankle_reacquisition(c['track'],poses(c),c['stride'],c['case'])


def test_real_source_alternative_and_missing_gap():
    c=case();original=deepcopy(c);a=recover(c)
    assert c==original and propose(c)==[c['case']['proposal']]
    assert [r['frame']+c['source_start_frame'] for r in a['recovered']]==[40264,40265,40266]
    assert [f+c['source_start_frame'] for f in a['disconnected_frames']]==list(range(40257,40264))
    assert [f+c['source_start_frame'] for f in a['missing_frames']]==list(range(40254,40264))
    for r in a['recovered']:
        views=next(v['views'] for v in c['case']['predictions'] if v['frame']==r['frame'])
        assert r['xy']==next(v['crop'][0][:2] for v in views if v['position']==1)
    assert a['new_spans'][0][1]<a['missing_frames'][0] and a['new_spans'][1][0]>a['missing_frames'][-1]


@pytest.mark.parametrize('fault',['no_raw','no_segments','empty_segments','no_pose','weak_pose',
    'weak_ankle','missing_pid','weak_wrist','nan_ankle','nan_box','missing_sample','no_gap',
    'camera_cut','identity_cut','competing_player','long_elapsed_gap','static_ankle'])
def test_proposal_requires_independent_pose_and_gap_support(fault):
    c=case();t=c['track'];f=c['case']['gap_frame'];h=c['case']['proposal']['previous_frame']
    if fault=='no_raw':t.pop('points_raw')
    if fault=='no_segments':t.pop('segments')
    if fault=='empty_segments':t['segments']=[]
    if fault=='no_pose':c['players']={}
    if fault=='missing_sample':t['accepted'][f+2]=False
    if fault=='no_gap':
        for g in range(h+1,f):t['accepted'][g]=True
    if fault=='camera_cut':t['break_frames']=[f]
    if fault=='identity_cut':t['identity_break_frames']=[f]
    if fault=='long_elapsed_gap':t['timestamps_s']=[v*5 for v in t['timestamps_s']]
    for ps in c['players'].values():
        for p in ps:
            if fault=='weak_pose':p['conf']=.1
            if fault=='weak_ankle':
                for k in p['kps'][15:17]:k[2]=.1
            if fault=='weak_wrist':
                for k in p['kps'][9:11]:k[2]=.1
            if fault=='missing_pid':p.pop('pid',None)
            if fault=='nan_ankle':
                for k in p['kps'][15:17]:k[0]=float('nan')
            if fault=='nan_box':p['box'][3]=float('nan')
            if fault=='static_ankle' and p.get('pid')==c['case']['proposal']['player_id']:
                p['kps'][16][:2]=[973,480]
        if fault=='competing_player':ps.extend({**deepcopy(p),'pid':'rival_'+p['pid']} for p in list(ps) if p.get('pid'))
    assert propose(c)==[]


@pytest.mark.parametrize('fault',['weak_crop','missing_view','misaligned_view','wrong_crop','truncated_probe',
    'duplicate_frame','stale_proposal','ankle_alternative','static_alternative','future_cut','long_tail'])
def test_recovery_needs_a_complete_separate_observed_ball_run(fault):
    c=case();sample=next(r for r in c['case']['predictions'] if r['frame']==40264-c['source_start_frame'])
    if fault=='weak_crop':sample['views'][0]['crop'][0][2]=.49
    if fault=='missing_view':sample['views'].pop()
    if fault=='misaligned_view':sample['views'][0]['window_start']+=1
    if fault=='wrong_crop':c['case']['crop'][0]+=1
    if fault=='truncated_probe':c['case']['predictions'].pop()
    if fault=='duplicate_frame':c['case']['predictions'].append(deepcopy(sample))
    if fault=='stale_proposal':c['case']['proposal']['relative_spread']+=.1
    if fault in ['ankle_alternative','static_alternative']:
        for r in c['case']['predictions']:
            if r['frame']<sample['frame']:continue
            for v in r['views']:
                v['crop']=[(c['track']['points_raw'][r['frame']][:] if fault=='ankle_alternative' else [998,461])+[.9]]
    if fault=='future_cut':c['track']['break_frames']=[c['case']['last_frame']+1]
    if fault=='long_tail':c['track']['segments'][-1][-1]+=1
    assert recover(c) is None


def test_time_origin_and_half_resolution_preserve_proposal():
    c=case();c['track']['timestamps_s']=[t+10000 for t in c['track']['timestamps_s']]
    c['case']['proposal']=propose(c)[0]
    assert len(recover(c)['recovered'])==3
    for k in ['width','height']:c['track'][k]/=2
    for k in ['points','points_raw']:c['track'][k]=[None if p is None else [v/2 for v in p] for p in c['track'][k]]
    for ps in c['players'].values():
        for p in ps:
            p['box']=[v/2 for v in p['box']]
            for k in p['kps']:k[:2]=[v/2 for v in k[:2]]
    assert [r['frame'] for r in propose(c)]==[c['case']['gap_frame']]


@pytest.mark.parametrize('source',json.loads((FIXTURES/'amateur_foot_paths.json').read_text()),
                         ids=lambda c:f"{c['clip_id']}_{c['source_start_frame']}")
def test_previous_ball_paths_and_low_ball_controls_are_not_reacquisition(source):
    t=dict(fps=source['fps'],width=source['width'],height=1080,points_raw=source['points'],
           accepted=[p is not None for p in source['points']],segments=source['segments'])
    assert propose_ankle_reacquisitions(t,{int(g):p for g,p in source['players'].items()},source['stride'])==[]


