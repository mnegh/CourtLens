"""Terminal context must not turn touches, edits or handling into new serves."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.rallies import segment,serve_hits
from courtlens.pipeline.terminal_context import resolve_net_hit_conflicts,terminal_event_bridges


def event(frame,kind='hit',source='auto'):
    return dict(frame=frame,type=kind,source=source)


def test_net_touch_requires_explicit_terminal_evidence():
    points=[[1,1]]*100;events=[event(10),event(30,'net_contact'),event(40)]
    assert len(segment(points,events,25))==1
    result=segment(points,events,25,terminal_frames=[30])
    assert result[0]['end_frame']==30
    assert result[1]['start_frame']==31
    assert result[1]['start_after_terminal']
    assert serve_hits(result,[dict(frame=10),dict(frame=40)],10,None)=={10}
    assert serve_hits(result,[dict(frame=10),dict(frame=40)],10,None,[40])=={10,40}


def test_terminal_input_cannot_split_an_ordinary_hit():
    events=[event(10),event(30),event(40)];points=[[1,1]]*100
    assert segment(points,events,25,terminal_frames=[30])==segment(points,events,25)


@pytest.mark.parametrize('boundary',['cut','serve'])
def test_observation_bridge_cannot_override_edit_or_serve(boundary):
    events=[event(10),event(70),event(80,'net_contact')]
    kwargs={'break_frames':[40]} if boundary=='cut' else {'serve_frames':[70]}
    result=segment([[1,1]]*100,events,25,terminal_frames=[80],event_gap_bridges=[(10,70)],**kwargs)
    assert len(result)==2 and result[0]['end_frame']<result[1]['start_frame']


@pytest.mark.parametrize('source,kind',[('manual','hit'),('confirmed','hit'),
    ('rejected','hit'),('auto','floor_bounce'),('auto','wall_bounce'),('auto','net_contact')])
def test_visual_conflict_preserves_protected_events(source,kind):
    events=[event(40,kind,source)];original=deepcopy(events)
    audit=[dict(reason='existing_event_at_onset',frame=39)]
    assert resolve_net_hit_conflicts(events,audit,25)==(events,[])
    assert events==original


def test_visual_conflict_replaces_only_the_automatic_hit_neighborhood():
    events=[event(10),event(40),event(41),event(50)]
    audit=[dict(reason='existing_event_at_onset',frame=39)]
    result,changes=resolve_net_hit_conflicts(events,audit,25)
    assert [(e['frame'],e['type']) for e in result]==[(10,'hit'),(39,'net_contact'),(50,'hit')]
    assert changes[0]['removed']==events[1:3]


def test_ambiguous_or_unverified_image_audit_cannot_override_a_hit():
    events=[event(40)]
    assert resolve_net_hit_conflicts(events,[dict(reason='background_motion',frame=39)],25)==(events,[])


def track(fps=25):
    n=4*fps
    return dict(fps=fps,width=1920,points_raw=[[float(f*3),100.] for f in range(n)],
        accepted=[True]*n,break_frames=[])


@pytest.mark.parametrize('fps',[25,50])
def test_short_observed_gap_before_terminal_can_bridge_missing_events(fps):
    t=track(fps);a,b,c=0,round(2.5*fps),round(3*fps)
    pairs,audit=terminal_event_bridges(t,[event(a),event(b),event(c,'net_contact')],[c])
    assert pairs==[(a,b)] and audit[0]['observed_fraction']==1


@pytest.mark.parametrize('problem',['cut','serve','missing','interpolation','stationary','distant_terminal'])
def test_unsupported_terminal_bridges_abstain(problem):
    t=track();serves=[];terminal=75
    if problem=='cut':t['break_frames']=[30]
    elif problem=='serve':serves=[30]
    elif problem=='missing':t['points_raw'][20:40]=[None]*20
    elif problem=='interpolation':t['accepted'][20:40]=[False]*20
    elif problem=='stationary':t['points_raw']=[[10.,10.]]*100
    elif problem=='distant_terminal':terminal=150
    assert terminal_event_bridges(t,[event(0),event(63)],[terminal],serves)[0]==[]


CASES=json.loads((Path(__file__).parent/'fixtures/amateur_terminal_context.json').read_text())['cases']


@pytest.mark.parametrize('case',CASES,ids=lambda c:str(c['source_terminal']))
def test_source_reviewed_terminal_windows(case):
    original=deepcopy(case);t=case['track'];terminal=case['terminal']
    bridges,_=terminal_event_bridges(t,case['events'],[terminal])
    after=segment(t['points'],case['events'],t['fps'],break_frames=t['break_frames'],
        terminal_frames=[terminal],event_gap_bridges=bridges)
    ending=[r for r in after if r['end_frame']==terminal]
    assert bool(ending)==case['expected_rally_ending']
    assert bridges==[tuple(p) for p in case['expected_bridges']]
    assert case==original
