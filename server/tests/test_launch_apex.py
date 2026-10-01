"""Source controls and conflicting-evidence tests for the launch/apex correction."""
from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest

from courtlens.pipeline.launch_apex import filter_launch_apexes


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_launch_apex_expansion.json').read_text())['cases']


def apply(case):
    return filter_launch_apexes(case['events'], case['track'],
                               {int(f): p for f, p in case['players'].items()}, case['stride'])


@pytest.mark.parametrize('case', cases(), ids=lambda c: f"{c['clip_id']}_{c['source_frame']}")
def test_reviewed_false_apexes_and_real_walls(case):
    original = deepcopy(case)
    kept, audit = apply(case)
    assert case == original
    target = next(e for e in case['events'] if e['frame']==case['frame'] and e['type']=='wall_bounce')
    assert (target not in kept) == case['remove']
    assert bool(audit) == case['remove']
    if case['remove']:
        assert len(audit)==1
        assert kept == [e for e in case['events'] if e is not target]
        assert len(audit[0]['departure']) >= 3
        assert audit[0]['launch_evidence']=='continuous_observed_racket_departure'


@pytest.mark.parametrize('fault', ['manual_wall','strong_wall','missing_confidence','no_launch',
    'no_player','weak_pose','missing_wrist','competing_player','missing_sample','nonfinite_sample',
    'identity_break','camera_cut','segment_gap','neighbor','same_frame_contact','no_departure_pose'])
def test_conflicting_or_missing_evidence_preserves_wall(fault):
    case=cases()[0];f=case['frame'];events=case['events'];track=case['track']
    target=next(e for e in events if e['frame']==f and e['type']=='wall_bounce')
    launch=next(e for e in reversed(events) if e['frame']<f);h=launch['frame'];pid=launch['player_id']
    if fault=='manual_wall':target['source']='manual'
    if fault=='strong_wall':target['confidence']=.9
    if fault=='missing_confidence':target.pop('confidence')
    if fault=='no_launch':launch['type']='floor_bounce'
    if fault=='no_player':launch.pop('player_id')
    if fault=='weak_pose':
        for players in case['players'].values():
            for p in players:p['conf']=.1
    if fault=='missing_wrist':
        for players in case['players'].values():
            for p in players:
                for k in [9,10]:p['kps'][k][2]=0
    if fault=='competing_player':
        for players in case['players'].values():
            own=next((p for p in players if p['pid']==pid),None)
            if own:players.append({**deepcopy(own),'pid':'competitor'})
    if fault=='missing_sample':track['accepted'][h+1]=False
    if fault=='nonfinite_sample':track['points_raw'][h+1][0]=float('nan')
    if fault=='identity_break':track['identity_break_frames']=[h+1]
    if fault=='camera_cut':track['break_frames']=[f]
    if fault=='segment_gap':track['segments']=[[0,h],[h+2,len(track['accepted'])-1]]
    if fault in ('neighbor','same_frame_contact'):
        events.append(dict(frame=(f if fault=='same_frame_contact' else f+1),type='hit',source='auto'))
    if fault=='no_departure_pose':
        case['players']={g:p for g,p in case['players'].items() if int(g)<=h}
    kept,audit=apply(case)
    assert target in kept and not audit


def test_event_order_does_not_change_decision():
    case=cases()[0];expected=apply(case)[1];case['events'].reverse()
    assert apply(case)[1]==expected


def test_default_processing_keeps_existing_behavior():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_launch_apexes'].default is False


@pytest.mark.parametrize('case', json.loads((Path(__file__).parent/'fixtures/amateur_launch_apex_activity.json').read_text())['cases'], ids=lambda c: str(c['source_start_frame']))
def test_real_continuing_rallies_survive_contact_reclassification(case):
    from courtlens.pipeline.launch_apex import rally_activity_frames
    from courtlens.pipeline.rallies import segment
    t=case['track']
    baseline=segment(t['points'],case['before'],t['fps'])
    initial=segment(t['points'],case['after'],t['fps'])
    assert initial!=baseline  # These source windows reproduce the lost play.
    activity=rally_activity_frames(case['after'],t,case['audit'])
    final=segment(t['points'],case['after'],t['fps'],activity_frames=activity)
    assert final==baseline


@pytest.mark.parametrize('fault', ['missing_hit','missing_point','unaccepted','camera_cut','identity_break','wrong_evidence','nonconsecutive'])
def test_activity_requires_current_observations_and_launch(fault):
    from courtlens.pipeline.launch_apex import rally_activity_frames
    c=cases()[0];events,audit=apply(c);h=audit[0]['launch_frame']
    assert rally_activity_frames(events,c['track'],audit)==[c['frame']]
    if fault=='missing_hit':events=[e for e in events if e['frame']!=h]
    if fault=='missing_point':c['track']['points_raw'][h+1]=None
    if fault=='unaccepted':c['track']['accepted'][h+1]=False
    if fault=='camera_cut':c['track']['break_frames']=[h+1]
    if fault=='identity_break':c['track']['identity_break_frames']=[h+1]
    if fault=='wrong_evidence':audit[0]['launch_evidence']='interpolated'
    if fault=='nonconsecutive':audit[0]['observed_launch_frames'].remove(h+1)
    assert rally_activity_frames(events,c['track'],audit)==[]


def test_activity_is_not_a_hit_or_winner_hint_and_obeys_boundaries():
    from courtlens.pipeline.rallies import segment
    points=[[1,1]]*200
    assert segment(points,[],25,activity_frames=[10,50])==[]
    assert segment(points,[dict(frame=10,type='wall_bounce')],25,activity_frames=[50])==[]
    events=[dict(frame=10,type='hit'),dict(frame=90,type='hit')]
    merged=segment(points,events,25,activity_frames=[50])
    assert len(merged)==1 and merged[0]['suggested_winner'] is None
    assert len(segment(points,events,25,break_frames=[70],activity_frames=[50]))==2
    assert len(segment(points,events,25,serve_frames=[90],activity_frames=[50]))==2
    terminal=[dict(frame=10,type='hit'),dict(frame=20,type='net_contact'),dict(frame=90,type='hit')]
    assert len(segment(points,terminal,25,terminal_frames=[20],activity_frames=[50]))==2
