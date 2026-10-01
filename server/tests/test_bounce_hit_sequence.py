import copy
import json
from pathlib import Path
import pytest
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.pipeline.bounce_hit_sequence import recover_pre_hit_floors
CASE=json.loads((Path(__file__).parent/'fixtures/amateur_bounce_hit_sequence.json').read_text())


def run(c,mapper=True):
    return recover_pre_hit_floors(c['events'],c['track'],{int(k):v for k,v in c['players'].items()},c['stride'],CourtMapper(c['calibration']) if mapper else None,get_spec('padel'))


def test_source_bounce_before_backhand_and_immutable_hit():
    c=copy.deepcopy(CASE);original=copy.deepcopy(c);events,audit=run(c)
    assert len(events)==1 and events[0]['frame']+c['source_start_frame']==28842
    row=audit[0]
    assert [f+c['source_start_frame'] for f in row['interval']]==[28842,28843]
    assert max(row['observed_frames'])+c['source_start_frame']==28847
    assert row['following_hit']+c['source_start_frame']==28850
    assert row['floor_wrist_distance']-row['approach_wrist_distance']>=.2
    assert c==original
    c['events']+=events
    assert run(c)==([],[])


@pytest.mark.parametrize('guard',['missing_ball','no_hit','cut','identity','no_pose','near_wrist','near_ankle','no_approach','existing_contact','no_calibration','smooth_flight'])
def test_incomplete_sequence_abstains(guard):
    c=copy.deepcopy(CASE);t=c['track'];lo=c['source_start_frame'];f=28843-lo
    if guard=='missing_ball':t['accepted'][f+1]=False
    if guard=='no_hit':c['events']=[]
    if guard=='cut':t['break_frames']=[f]
    if guard=='identity':t['identity_break_frames']=[f]
    if guard=='no_pose':c['players']={}
    if guard in ('near_wrist','near_ankle'):
        for ps in c['players'].values():
            ps[0]['kps'][9 if guard=='near_wrist' else 15]=[1223,751,.99]
    if guard=='no_approach':
        for ps in c['players'].values():
            for p in ps:
                if p.get('pid')=='near_a':
                    for k in p['kps'][9:11]:k[:2]=[1800,400]
    if guard=='existing_contact':c['events'].append(dict(frame=f-1,type='floor_bounce',source='human'))
    if guard=='smooth_flight':
        for g in range(f-6,f+6):t['points_raw'][g]=[1200+10*(g-f),750+30*(g-f)]
    assert run(c,mapper=guard!='no_calibration')==([],[])
