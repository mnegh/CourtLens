"""Contact typing must require ball and player evidence together."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtlens.pipeline.contact_context import resolve_floor_hits


class Court:
    def on_ground(self, points):
        return np.ones(len(points), dtype=bool)

    def to_court(self, points):
        return np.tile([5., 10.], (len(points), 1))


def context(fps=25):
    f = fps
    t = (np.arange(3*fps)-f)/fps
    points = np.column_stack([900+40*t,500-np.abs(t)*200]).tolist()
    track = dict(points_raw=points, points=points, accepted=[True]*len(t),
                 segments=[[0,len(t)-1]], fps=fps, width=1920)
    players = [dict(box=[x,300,x+60,500],kps=[[0,0,0]]*9+[[x+30,400,1]]*2)
               for x in [200,1200,1600]]
    return f, track, {f:players}, Court(), SimpleNamespace(width=10,length=20)


@pytest.mark.parametrize('fps',[25,30,50,60])
def test_floor_retyping_uses_observed_reversal_and_distant_wrists(fps):
    f,t,p,m,s=context(fps)
    event=dict(frame=f,type='hit',confidence=.9,player='near',player_id='a')
    changes=resolve_floor_hits([event],t,p,3,m,s)
    assert event['type']=='floor_bounce' and event['frame']==f
    assert 'player_id' not in event and event['confidence']<=.65
    assert changes[0]['source']=='inferred'


def test_floor_retyping_abstains_on_missing_evidence_or_contact_ambiguity():
    f,t,p,m,s=context()
    original=dict(frame=f,type='hit')
    for condition in ['missing_ball','cut','identity','missing_players','near_wrist','missing_near_wrist','horizontal_reverse','manual','neighbor','no_calibration']:
        tr=copy.deepcopy(t);players=copy.deepcopy(p);event=dict(original);mapper=m
        events=[event]
        if condition=='missing_ball':tr['accepted'][f-3:f+4]=[False]*7
        elif condition=='cut':tr['break_frames']=[f]
        elif condition=='identity':tr['segments']=[[0,f-1],[f,len(tr['points_raw'])-1]]
        elif condition=='missing_players':players={}
        elif condition=='near_wrist':players[f][0]['kps'][9]=[900,500,1]
        elif condition=='missing_near_wrist':players[f][0]=dict(box=[870,300,930,510],kps=[])
        elif condition=='horizontal_reverse':
            for i in range(f+1,len(tr['points_raw'])):tr['points_raw'][i][0]=900-400*(i-f)/tr['fps']
        elif condition=='manual':event['source']='manual'
        elif condition=='neighbor':events.append(dict(frame=f+1,type='wall_bounce'))
        elif condition=='no_calibration':mapper=None
        assert not resolve_floor_hits(events,tr,players,3,mapper,s),condition
        assert event['type']=='hit',condition


def test_reviewed_floor_bounce_retypes_without_filled_observations():
    from courtlens.court.calibrate import CourtMapper
    fixture=json.loads((Path(__file__).parent/'fixtures/amateur_floor_context.json').read_text())
    event=dict(frame=fixture['event_frame'],type='hit',confidence=.85)
    changes=resolve_floor_hits([event],fixture['track'],
        {int(k):v for k,v in fixture['players'].items()},fixture['stride'],
        CourtMapper(fixture['calibration']),SimpleNamespace(width=10,length=20))
    assert len(changes)==1 and event['type']=='floor_bounce'
    assert event['frame']+fixture['source_start_frame']==10922
    assert all(fixture['track']['accepted'][f] for f in changes[0]['observed_frames'])
