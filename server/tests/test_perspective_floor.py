import copy
import json
from pathlib import Path
import pytest
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.pipeline.perspective_floor import recover_perspective_floors
CASE=json.loads((Path(__file__).parent/'fixtures/amateur_perspective_floor.json').read_text())


def run(c,mapper=True):
    return recover_perspective_floors(c['events'],c['track'],{int(k):v for k,v in c['players'].items()},c['stride'],CourtMapper(c['calibration']) if mapper else None,get_spec('padel'))


def test_source_bounce_keeps_downward_image_motion():
    c=copy.deepcopy(CASE);original=copy.deepcopy(c);events,audit=run(c)
    assert len(events)==1 and events[0]['frame']+c['source_start_frame']==34250
    assert events[0]['type']=='floor_bounce' and audit[0]['outgoing_speed_px_s']<.35*audit[0]['incoming_speed_px_s']
    assert c==original
    c['events']+=events
    assert run(c)==([],[])


@pytest.mark.parametrize('guard',['missing_ball','no_hit','distant_hit','cut','identity','near_wrist','near_ankle','missing_near_ankles','missing_player','existing_contact','no_calibration','smooth_flight'])
def test_missing_or_conflicting_evidence_abstains(guard):
    c=copy.deepcopy(CASE);t=c['track'];center=34250-c['source_start_frame']
    if guard=='missing_ball':t['accepted'][center+1]=False
    if guard=='no_hit':c['events']=[]
    if guard=='distant_hit':c['events'][0]['frame']=-100
    if guard=='cut':t['break_frames']=[center]
    if guard=='identity':t['identity_break_frames']=[center]
    if guard=='existing_contact':c['events'].append(dict(frame=center+1,type='hit',source='human'))
    if guard=='missing_player':
        for ps in c['players'].values():ps.pop()
    if guard in ('near_wrist','near_ankle','missing_near_ankles'):
        for ps in c['players'].values():
            p=ps[0];x,y=t['points_raw'][center]
            if guard=='near_wrist':p['kps'][9]=[x,y,.95]
            if guard=='near_ankle':p['kps'][15]=[x,y,.95]
            if guard=='missing_near_ankles':
                p['box']=[x-30,y-100,x+30,y+10]
                for k in p['kps'][15:17]:k[2]=0
    if guard=='smooth_flight':
        for f in range(center-3,center+4):t['points_raw'][f]=[1020,730+30*(f-center)]
    assert run(c,mapper=guard!='no_calibration')==([],[])
