"""Handling evidence must not erase racket contacts or use filled detections."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.contact_context import filter_wrist_holds


def scene(fps=25, width=1920):
    n=3*fps;f=fps;scale=width/1920
    points=[];poses={}
    for g in range(n):
        wrist=[(500+g)*scale,400*scale,.95]
        kps=[[0,0,0] for _ in range(17)];kps[9]=wrist
        poses[g]=[dict(pid='p',box=[400*scale,200*scale,600*scale,600*scale],kps=kps)]
        points.append([wrist[0]+10*scale,wrist[1]+5*scale])
    track=dict(points_raw=points,points=points,accepted=[True]*n,
               segments=[[0,n-1]],break_frames=[],fps=fps,width=width)
    return [dict(frame=f,type='hit',source='auto')],track,poses


@pytest.mark.parametrize('fps,width',[(25,1920),(30,960),(50,1920),(60,1280)])
def test_sustained_hand_ball_is_suppressed_across_frame_rates(fps,width):
    events,track,poses=scene(fps,width)
    kept,audit=filter_wrist_holds(events,track,poses,3)
    assert kept==[] and len(audit)==1
    assert audit[0]['player_id']=='p'
    assert all(track['accepted'][g] for g in audit[0]['observed_frames'])


@pytest.mark.parametrize('change',['manual','protected','missing_ball','filled_ball',
    'missing_pose','weak_wrist','identity','cut','fast_departure','visible_ball_missing_pose'])
def test_ambiguous_or_protected_contact_survives(change):
    events,t,p=scene();f=events[0]['frame'];protected=()
    if change=='manual':events[0]['source']='manual'
    if change=='protected':protected=(f,)
    if change=='missing_ball':t['accepted']=None
    if change=='filled_ball':t['accepted']=[False]*len(t['points'])
    if change=='missing_pose':p={}
    if change=='weak_wrist':
        for ps in p.values():ps[0]['kps'][9][2]=.4
    if change=='identity':t['segments']=[[0,f],[f+1,len(t['points'])-1]]
    if change=='cut':t['break_frames']=[f+1]
    if change=='fast_departure':
        for g in range(f+1,len(t['points'])):t['points_raw'][g][0]+=100
    if change=='visible_ball_missing_pose':
        for g in range(f-2,f+3):p[g]=[]
    assert filter_wrist_holds(events,t,p,0,protected)==(events,[])


def test_real_catches_are_distinct_from_reviewed_forehand_and_overhead():
    cases=json.loads((Path(__file__).parent/'fixtures/amateur_wrist_context.json').read_text())
    for case in cases:
        original=deepcopy(case)
        events=case['events'];t=case['track'];p={int(k):v for k,v in case['players'].items()}
        kept,audit=filter_wrist_holds(events,t,p,case['stride'])
        assert bool(audit)==case['suppress'],case['name']
        assert len(kept)==(0 if case['suppress'] else 1)
        assert case==original  # the filter never rewrites reference/input evidence
