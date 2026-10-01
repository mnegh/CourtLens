import copy
import json
from pathlib import Path
import pytest
from courtlens.pipeline.hit_timing import refine_hits_after_floor
from courtlens.court.calibrate import CourtMapper
CASE=json.loads((Path(__file__).parent/'fixtures/amateur_hit_timing.json').read_text())


def run(c,mapper=None):
    return refine_hits_after_floor(c['events'],c['track'],{int(k):v for k,v in c['players'].items()},c['stride'],mapper)


def test_real_observed_backhand_moves_one_frame_and_preserves_track():
    c=copy.deepcopy(CASE);track=copy.deepcopy(c['track']);events=copy.deepcopy(c['events'])
    hit=next(e for e in c['events'] if e['type']=='hit');hit.update(court_x=999,court_y=999)
    rows=run(c);lo=c['source_start_frame']
    assert len(rows)==1 and rows[0]['previous_frame']+lo==28850 and rows[0]['frame']+lo==28849
    assert c['track']==track and len(c['events'])==len(events)
    assert hit in c['events'] and 'court_x' not in hit and 'court_y' not in hit
    assert run(c)==[]


@pytest.mark.parametrize('guard',['no_floor','missing_point','cut','identity','human','no_pose','weak_wrist','nearby_contact','smooth_flight'])
def test_uncertain_or_protected_timing_stays_put(guard):
    c=copy.deepcopy(CASE);t=c['track'];lo=c['source_start_frame'];old=28850-lo
    if guard=='no_floor':c['events']=[e for e in c['events'] if e['type']!='floor_bounce']
    if guard=='missing_point':t['accepted'][28846-lo]=False
    if guard=='cut':t['break_frames']=[old-1]
    if guard=='identity':t['identity_break_frames']=[old-1]
    if guard=='human':
        for e in c['events']:
            if e['type']=='hit':e['source']='human'
    if guard=='no_pose':c['players']={}
    if guard=='weak_wrist':
        for ps in c['players'].values():
            for p in ps:
                for k in p['kps'][9:11]:k[2]=0
    if guard=='nearby_contact':c['events'].append(dict(frame=old+1,type='wall_bounce',source='auto'))
    if guard=='smooth_flight':
        for f in range(old-6,old+6):t['points_raw'][f]=[1200+10*f,500+20*f]
    before=copy.deepcopy(c['events']);assert run(c)==[]
    assert c['events']==sorted(before,key=lambda e:e['frame'])


def test_retimed_contact_coordinates_follow_inferred_point():
    c=copy.deepcopy(CASE);mapper=CourtMapper(c['calibration']);rows=run(c,mapper)
    assert rows
    hit=next(e for e in c['events'] if e['type']=='hit')
    assert -100<hit['court_x']<100 and -100<hit['court_y']<100
