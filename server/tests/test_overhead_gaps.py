import copy
import json
from pathlib import Path
import pytest
from courtlens.pipeline.overhead_gaps import recover_overhead_gaps

CASE=json.loads((Path(__file__).parent/'fixtures/amateur_overhead_gap.json').read_text())


def run(case):
    return recover_overhead_gaps(case['events'],case['track'],
        {int(k):v for k,v in case['players'].items()},case['stride'])


def test_source_overhead_replaces_false_walls_without_inventing_observations():
    case=copy.deepcopy(CASE);original=copy.deepcopy(case)
    events,audit=run(case)
    assert len(audit)==1
    row=audit[0];lo=case['source_start_frame']
    assert row['frame']+lo==34243 and [f+lo for f in row['gap_frames']]==[34242,34243]
    assert [(e['frame']+lo,e['type']) for e in row['replaced']]==[(34241,'wall_bounce'),(34245,'wall_bounce')]
    assert any(e['type']=='hit' and e['frame']+lo==34243 for e in events)
    assert case==original
    again,changes=recover_overhead_gaps(events,case['track'],{int(k):v for k,v in case['players'].items()},3)
    assert again==events and changes==[]


def test_camera_retimed_weak_wall_uses_gap_interval_for_ownership():
    case=copy.deepcopy(CASE);lo=case['source_start_frame']
    event=next(e for e in case['events'] if e['frame']+lo==34241)
    event['frame']-=1
    event['confidence']=.7  # Actual heuristic wall confidence in both replays.
    events,audit=run(case)
    assert len(audit)==1 and audit[0]['frame']+lo==34243
    assert [(e['frame']+lo,e['type']) for e in audit[0]['replaced']]==[
        (34240,'wall_bounce'),(34245,'wall_bounce')]


@pytest.mark.parametrize('confidence',[None,float('nan'),float('inf'),.71,.99])
def test_gap_fringe_cannot_absorb_confident_or_unscored_contact(confidence):
    case=copy.deepcopy(CASE);lo=case['source_start_frame']
    event=next(e for e in case['events'] if e['frame']+lo==34241)
    event.update(frame=34240-lo,confidence=confidence)
    events,audit=run(case)
    assert not audit


@pytest.mark.parametrize('guard',['cut','identity','weak_wrist','missing_pose','human','existing_hit','no_bounce','no_departure','too_long_gap','previous_contact','following_contact'])
def test_abstains_without_complete_contact_evidence(guard):
    c=copy.deepcopy(CASE);lo=c['source_start_frame'];t=c['track']
    if guard=='cut':t['break_frames']=[34243-lo]
    if guard=='identity':t['identity_break_frames']=[34243-lo]
    if guard=='missing_pose':c['players']={}
    if guard=='weak_wrist':
        for players in c['players'].values():
            for p in players:
                for k in p['kps'][9:11]:k[2]=.1
    if guard=='human':
        for e in c['events']:e['source']='human'
    if guard=='existing_hit':c['events'].append(dict(frame=34243-lo,type='hit',source='auto'))
    if guard=='previous_contact':c['events'].append(dict(frame=34240-lo,type='hit',source='auto'))
    if guard=='following_contact':c['events'].append(dict(frame=34247-lo,type='floor_bounce',source='auto'))
    if guard=='no_bounce':c['events']=[]
    if guard=='no_departure':
        for f in range(34247-lo,len(t['accepted'])):t['accepted'][f]=False
    if guard=='too_long_gap':
        for f in range(34241-lo,34246-lo):t['accepted'][f]=False
    events,audit=run(c)
    assert audit==[]
    assert events==sorted(c['events'],key=lambda e:e['frame'])
