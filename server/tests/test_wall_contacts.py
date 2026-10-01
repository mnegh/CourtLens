import copy
import inspect
import json
from pathlib import Path
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.wall_contacts import retype_side_wall_hits, side_wall_point, _fit_turn
import numpy as np

CASE=json.loads((Path(__file__).parent/'fixtures/amateur_side_wall.json').read_text())
RACKET_CONTROLS=json.loads((Path(__file__).parent/'fixtures/amateur_side_wall_racket_controls.json').read_text())['cases']
OFFSET_CASE=json.loads((Path(__file__).parent/'fixtures/amateur_wall_turn.json').read_text())


def run(c):
    return retype_side_wall_hits(c['events'],c['track'],{int(k):v for k,v in c['players'].items()},
                                c['calibration'],get_spec('padel'),c['stride'])


def test_real_wall_replaces_false_hit_without_moving_ball_or_timestamp():
    c=copy.deepcopy(CASE);track=copy.deepcopy(c['track']);f=24480-c['source_start_frame']
    ev=next(e for e in c['events'] if e['frame']==f);ev.update(player='near',player_id='near_b',confidence=.99)
    audit=run(c)
    assert len(audit)==1 and audit[0]['frame']==f
    assert ev['type']=='wall_bounce' and ev['frame']==f and ev['confidence']==.7
    assert 'player' not in ev and 'player_id' not in ev
    assert ev['court_x']==0 and 7<ev['court_y']<9
    assert c['track']==track and run(c)==[]


@pytest.mark.parametrize('guard',['human','manual','no_calibration','poor_calibration','missing_point',
    'unobserved','cut','identity','neighbor_contact','missing_player','missing_feet','weak_wrist',
    'near_wrist','near_feet','smooth_flight','no_reversal'])
def test_ambiguous_geometry_motion_or_player_clearance_preserves_hit(guard):
    c=copy.deepcopy(CASE);f=24480-c['source_start_frame'];t=c['track']
    hit=next(e for e in c['events'] if e['frame']==f)
    if guard in ('human','manual'):hit['source']=guard
    if guard=='no_calibration':c['calibration']={}
    if guard=='poor_calibration':c['calibration']['pose_reproj_error_px']=15
    if guard=='missing_point':t['points_raw'][f+2]=None
    if guard=='unobserved':t['accepted'][f-2]=False
    if guard=='cut':t['break_frames']=[f]
    if guard=='identity':t['identity_break_frames']=[f]
    if guard=='neighbor_contact':c['events'].append(dict(frame=f+3,type='floor_bounce',source='auto'))
    for players in c['players'].values():
        if guard=='missing_player':players.pop()
        if guard=='missing_feet':players[0].pop('feet_court',None)
        if guard=='weak_wrist':players[0]['kps'][9][2]=.2
        if guard=='near_wrist':players[0]['kps'][9]=t['points_raw'][f]+[.99]
        if guard=='near_feet':players[0]['feet_court']=[0.,8.]
    if guard in ('smooth_flight','no_reversal'):
        for j in range(f-5,f+6):
            t['points_raw'][j]=[469+3*(j-f),434-4*(j-f)+(0.1*(j-f)**2 if guard=='smooth_flight' else 0)]
    before=copy.deepcopy(c['events']);assert run(c)==[] and c['events']==before


def test_visible_players_without_assigned_ids_still_supply_clearance():
    c=copy.deepcopy(CASE)
    for players in c['players'].values():
        for player in players:player['pid']=None
    assert len(run(c))==1


@pytest.mark.parametrize('source', RACKET_CONTROLS, ids=lambda c: c['source_package_id'])
def test_source_reviewed_racket_turns_are_not_walls_despite_matching_geometry(source):
    c=copy.deepcopy(source);f=c['source_contact_frame']-c['source_start_frame']
    # Remove other event hypotheses to exercise the player guard itself.
    c['events']=[e for e in c['events'] if e['frame']==f and e['type']=='hit']
    assert len(c['events'])==1
    t=c['track'];wall=side_wall_point(t['points_raw'][f],c['calibration'],get_spec('padel'))
    assert wall is not None
    count=max(4,round(.08*t['fps']))
    fits=[_fit_turn(t['points_raw'],f,n,t['fps'],t['width']/1920,
                   np.asarray(wall['inward_image'])) for n in (count,count+1)]
    assert all(fit is not None for fit in fits)
    assert abs(fits[0]['subframe']-fits[1]['subframe'])<.5
    before=copy.deepcopy(c)
    assert run(c)==[]
    assert c==before


def test_real_floor_turn_is_not_retyped_as_a_side_wall():
    c=copy.deepcopy(CASE);f=24471-c['source_start_frame']
    floor=next(e for e in c['events'] if e['frame']==f)
    # Even a hypothetical false hit label at this observed floor turn must not
    # be turned into a wall merely because the ball is near a side panel.
    floor['type']='hit'
    audit=run(c)
    assert floor['type']=='hit' and all(row['frame']!=f for row in audit)


def test_option_is_disabled_by_default():
    from courtlens.pipeline.events import run as detect
    assert inspect.signature(detect).parameters['experimental_side_wall_typing'].default is False


def test_source_wall_with_offset_timestamp_and_obscured_wrist_is_recovered():
    c=copy.deepcopy(OFFSET_CASE);before=copy.deepcopy(c['track'])
    audit=run(c);f=12266-c['source_start_frame']
    assert len(audit)==1 and audit[0]['frame']==f
    assert next(e for e in c['events'] if e['frame']==f)['type']=='wall_bounce'
    assert c['track']==before
    assert all(12265<=fit['subframe']+c['source_start_frame']<=12266 for fit in audit[0]['fits'])
    assert any(p['body_box_clearance'] is not None for row in audit[0]['player_clearance'] for p in row['players'])


@pytest.mark.parametrize('guard',['near_box','cropped_box','weak_shoulder','weak_ankle',
    'crouched','near_visible_wrist','adjacent_cut','adjacent_identity','adjacent_missing',
    'adjacent_contact'])
def test_new_wall_recovery_abstains_without_complete_reach_or_motion_evidence(guard):
    c=copy.deepcopy(OFFSET_CASE);f=12266-c['source_start_frame']
    for players in c['players'].values():
        player=players[0]
        if guard=='near_box':player['box'][0]=c['track']['points_raw'][f][0]-1
        if guard=='cropped_box':player['box'][1]=0
        if guard=='weak_shoulder':player['kps'][5][2]=.2
        if guard=='weak_ankle':player['kps'][15][2]=.2
        if guard=='crouched':player['kps'][15][1]=player['kps'][5][1]+10
        if guard=='near_visible_wrist':player['kps'][9]=c['track']['points_raw'][f]+[.99]
    # The alternative window reaches one frame earlier than the original.
    if guard=='adjacent_cut':c['track']['break_frames']=[f-5]
    if guard=='adjacent_identity':c['track']['identity_break_frames']=[f-5]
    if guard=='adjacent_missing':c['track']['accepted'][f-6]=False
    if guard=='adjacent_contact':c['events'].append(dict(frame=f-6,type='floor_bounce',source='auto'))
    before=copy.deepcopy(c)
    assert run(c)==[] and c==before
