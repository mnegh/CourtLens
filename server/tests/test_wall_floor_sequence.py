import copy
import inspect
import json
from pathlib import Path
import pytest
import numpy as np

from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.pipeline.wall_floor_sequence import retype_wall_floor_sequences, _joint_fit

FIXTURES=Path(__file__).parent/'fixtures'
CASE=json.loads((FIXTURES/'amateur_wall_floor.json').read_text())


def run(c):
    return retype_wall_floor_sequences(c['events'],c['track'],{int(k):v for k,v in c['players'].items()},
        c['calibration'],get_spec('padel'),c['stride'],CourtMapper(c['calibration']))


def test_observed_wall_and_floor_are_corrected_together_without_altering_track():
    c=copy.deepcopy(CASE);before=copy.deepcopy(c['track']);previous=copy.deepcopy(c['events']);audit=run(c)
    assert len(audit)==1
    row=audit[0];offset=c['source_start_frame']
    assert (row['frame']+offset,row['floor_frame']+offset)==(26332,26337)
    assert [(e['frame']+offset,e['type']) for e in c['events'][-2:]]==[(26332,'wall_bounce'),(26337,'floor_bounce')]
    assert c['events'][:-2]==previous[:-2]
    assert c['track']==before and run(c)==[]
    assert row['ground_pose'][0]>.15 and row['ground_pose'][1]<19.85
    assert row['ground_homography'][1]>20  # Preserve, rather than hide, disagreement.
    assert all(26337<=f['floor_subframe']+offset<=26338 for f in row['fits'])


@pytest.mark.parametrize('guard',['human_first','human_second','strong_wall','missing_confidence',
    'missing_point','masked','cut','identity','other_contact','missing_player','weak_wrist',
    'near_wrist','near_floor_wrist','near_feet','poor_pose','no_floor_turn','no_wall_turn'])
def test_uncertain_or_protected_sequences_do_not_partially_change(guard):
    c=copy.deepcopy(CASE);f=26332-c['source_start_frame'];g=26337-c['source_start_frame'];t=c['track']
    hit=next(e for e in c['events'] if e['frame']==f)
    second=next(e for e in c['events'] if e['frame']==g-1)
    if guard=='human_first':hit['source']='human'
    if guard=='human_second':second['source']='human'
    if guard=='strong_wall':second['confidence']=.95
    if guard=='missing_confidence':second.pop('confidence')
    if guard=='missing_point':t['points_raw'][g+3]=None
    if guard=='masked':t['accepted'][g+3]=False
    if guard=='cut':t['break_frames']=[g+2]
    if guard=='identity':t['identity_break_frames']=[g+2]
    if guard=='other_contact':c['events'].append(dict(frame=g+3,type='hit',source='auto'))
    if guard=='poor_pose':c['calibration']['pose_reproj_error_px']=15
    for players in c['players'].values():
        if guard=='missing_player':players.pop()
        if guard=='weak_wrist':players[0]['kps'][9][2]=.2
        if guard in ('near_wrist','near_floor_wrist'):
            players[0]['kps'][9]=t['points_raw'][f if guard=='near_wrist' else g]+[.99]
        if guard=='near_feet':players[0]['feet_court']=[0.,15.5]
    if guard=='no_floor_turn':
        for j in range(f+1,len(t['points_raw'])):t['points_raw'][j]=[710+10*(j-f),460+3*(j-f)]
    if guard=='no_wall_turn':
        for j in range(f-6,f):t['points_raw'][j]=[710+10*(j-f),460+3*(j-f)]
    before=copy.deepcopy(c['events']);assert run(c)==[] and c['events']==before


@pytest.mark.parametrize('source',json.loads((FIXTURES/'amateur_side_wall_racket_controls.json').read_text())['cases'],ids=lambda c:c['source_package_id'])
def test_reviewed_racket_controls_keep_their_hit(source):
    c=copy.deepcopy(source)
    for e in c['events']:e['confidence']=.7
    before=copy.deepcopy(c['events']);assert run(c)==[] and c['events']==before


def test_existing_confirmed_wall_and_floor_control_are_unchanged():
    c=json.loads((FIXTURES/'amateur_side_wall.json').read_text());before=copy.deepcopy(c['events'])
    assert run(c)==[] and c['events']==before


def test_smooth_image_apex_after_wall_is_not_a_second_contact():
    # Exact continuous flight has an image-y maximum, but no floor impulse.
    wall,floor=6,11
    points=[[700+(-5*(j-wall) if j<wall else 10*(j-wall)),471-1.5*(j-floor)**2]
            for j in range(20)]
    assert _joint_fit(points,wall,floor,4,5,25,1,np.array([1.,0.])) is None


def test_option_is_disabled_by_default():
    from courtlens.pipeline.events import run as detect
    assert inspect.signature(detect).parameters['experimental_wall_floor_sequence'].default is False
