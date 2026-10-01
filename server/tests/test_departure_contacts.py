import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.departure_contacts import refine_departure_contacts, _smooth_departure_wall

CASES=json.loads((Path(__file__).parent/'fixtures/amateur_departure_contacts.json').read_text())


def run(c):
    return refine_departure_contacts(c['events'],c['track'],
        {int(k):v for k,v in c['players'].items()},c['stride'])


def test_forehand_and_false_walls_resolved_together_without_changing_track():
    c=copy.deepcopy(CASES[0]);track=copy.deepcopy(c['track']);lo=c['source_start_frame']
    hit=next(e for e in c['events'] if e['type']=='hit')
    hit.update(court_x=999,court_y=999)
    kept,hits,walls=run(c)
    assert kept==[hit] and hit['frame']+lo==9839
    assert 'court_x' not in hit and 'court_y' not in hit
    assert [w['frame']+lo for w in walls]==[9845,9851]
    assert len(hits)==1 and c['track']==track
    assert refine_departure_contacts(kept,c['track'],{int(k):v for k,v in c['players'].items()},c['stride'])==(kept,[],[])


@pytest.mark.parametrize('guard',['human_hit','strong_wall','human_wall','floor_in_path','missing_outgoing',
    'kink_at_wall','missing_incoming','no_gap','cut','identity','no_pose','no_departure'])
def test_joint_change_abstains_when_either_contact_or_wall_is_unsupported(guard):
    c=copy.deepcopy(CASES[0]);t=c['track'];lo=c['source_start_frame'];old=9838-lo;wall=9845-lo
    if guard=='human_hit': c['events'][0]['source']='human'
    if guard=='strong_wall': next(e for e in c['events'] if e['frame']==wall)['confidence']=.8
    if guard=='human_wall': next(e for e in c['events'] if e['frame']==wall)['source']='human'
    if guard=='floor_in_path': next(e for e in c['events'] if e['frame']==wall)['type']='floor_bounce'
    if guard=='missing_outgoing': t['accepted'][9846-lo]=False
    if guard=='kink_at_wall':
        for f in range(wall+1,len(t['accepted'])):
            if t['points_raw'][f] is not None: t['points_raw'][f][0]+=15*(f-wall)
    if guard=='missing_incoming': t['accepted'][old-1]=False
    if guard=='no_gap': t['accepted'][old+1]=True
    if guard=='cut': t['break_frames']=[old+2]
    if guard=='identity': t['identity_break_frames']=[old+2]
    if guard=='no_pose': c['players']={}
    if guard=='no_departure':
        for ps in c['players'].values():
            for p in ps:
                if p.get('pid')=='near_b':
                    for k in (9,10):p['kps'][k][2]=0
    before=copy.deepcopy(c['events']);kept,hits,walls=run(c)
    assert kept==before and hits==[] and walls==[]


def test_strong_later_wall_survives_while_earlier_joint_change_proceeds():
    c=copy.deepcopy(CASES[0]);lo=c['source_start_frame']
    late=next(e for e in c['events'] if e['frame']==9851-lo);late['confidence']=.9
    kept,hits,walls=run(c)
    assert late in kept and len(hits)==1
    assert [w['frame']+lo for w in walls]==[9845]


@pytest.mark.parametrize('frame',[24478,24479,24480])
def test_actual_reviewed_wall_turn_is_not_smooth_departure(frame):
    c=CASES[1];f=frame-c['source_start_frame']
    wall=dict(frame=f,type='wall_bounce',source='auto',confidence=.7)
    assert _smooth_departure_wall(wall,c['track']['points_raw'],list(range(f-2,f+3)),50,1) is None
    # The saved pipeline mistypes this wall as a hit; the new rule must not
    # remove a wall supplied by a reviewed correction either.
    c=copy.deepcopy(c);c['events'].append({**wall,'source':'human'})
    before=copy.deepcopy(c['events']);kept,hits,walls=run(c)
    assert kept==sorted(before,key=lambda e:e['frame']) and not hits and not walls


@pytest.mark.parametrize('boundary',['cut','identity','floor'])
def test_later_apex_check_stops_at_intervening_boundary(boundary):
    c=copy.deepcopy(CASES[0]);lo=c['source_start_frame'];f=9849-lo
    if boundary=='cut':c['track']['break_frames']=[f]
    if boundary=='identity':c['track']['identity_break_frames']=[f]
    if boundary=='floor':c['events'].append(dict(frame=f,type='floor_bounce',source='auto',confidence=.9))
    kept,hits,walls=run(c)
    assert len(hits)==1 and [w['frame']+lo for w in walls]==[9845]
    assert any(e['frame']+lo==9851 for e in kept)


def test_option_is_disabled_by_default():
    from courtlens.pipeline.events import run as detect
    assert inspect.signature(detect).parameters['experimental_departure_contacts'].default is False
