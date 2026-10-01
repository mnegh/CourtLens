"""Source-reviewed apexes, retained wall controls and evidence withdrawal."""
from copy import deepcopy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.floor_apex import filter_floor_apexes, floor_activity_frames
from courtlens.pipeline.launch_apex import rally_activity_frames


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_floor_apex.json').read_text())


def apply(c):
    return filter_floor_apexes(c['events'], c['track'], c['calibration'], get_spec('padel'))


@pytest.mark.parametrize('case', cases(), ids=lambda c: f"{c['clip_id']}_{c['source_frame']}")
def test_recorded_source_decisions(case):
    original = deepcopy(case)
    kept, audit = apply(case)
    assert case == original
    target = next(e for e in case['events'] if e['type']=='wall_bounce' and e['frame']==case['frame'])
    assert (target not in kept) == case['remove']
    assert all(e in case['events'] for e in kept)
    assert rally_activity_frames(kept, case['track'], audit) == []


def test_reviewed_removals_are_the_five_observed_free_apexes():
    assert {(c['clip_id'], c['source_frame']) for c in cases() if c['remove']} == {
        ('c170e73fad08', f) for f in [1538, 19750, 23796, 27088, 31406]}


@pytest.mark.parametrize('fault', ['manual_wall','strong_wall','no_wall_confidence',
    'missing_raw','missing_segments','empty_segments','unobserved_floor','unobserved_flight',
    'nan_pixel','camera_cut','identity_cut','no_floor','weak_floor','nan_floor_confidence',
    'wrong_floor_type','competing_contact','same_frame_contact','no_floor_turn',
    'missing_calibration_error','bad_calibration','nan_calibration_error','long_gap'])
def test_missing_or_conflicting_evidence_keeps_wall(fault):
    c = next(c for c in cases() if c['remove'])
    t = c['track']; f = c['frame']
    wall = next(e for e in c['events'] if e['type']=='wall_bounce' and e['frame']==f)
    floor = next(e for e in reversed(c['events']) if e['frame']<f and e['type']=='floor_bounce')
    h = floor['frame']
    if fault=='manual_wall': wall['source']='manual'
    if fault=='strong_wall': wall['confidence']=.9
    if fault=='no_wall_confidence': wall['confidence']=None
    if fault=='missing_raw': t.pop('points_raw')
    if fault=='missing_segments': t.pop('segments')
    if fault=='empty_segments': t['segments']=[]
    if fault=='unobserved_floor': t['accepted'][h]=False
    if fault=='unobserved_flight': t['accepted'][h+1]=False
    if fault=='nan_pixel': t['points_raw'][h+1]=[float('nan'),1]
    if fault=='camera_cut': t['break_frames']=[h+1]
    if fault=='identity_cut': t['identity_break_frames']=[h+1]
    if fault=='no_floor': c['events'].remove(floor)
    if fault=='weak_floor': floor['confidence']=.69
    if fault=='nan_floor_confidence': floor['confidence']=float('nan')
    if fault=='wrong_floor_type': floor['type']='hit'
    if fault in ('competing_contact','same_frame_contact'):
        c['events'].append(dict(frame=f+(fault=='competing_contact'),type='hit',confidence=.9))
    if fault=='no_floor_turn': t['points_raw'][h-3][1]=t['points_raw'][h][1]+10
    if fault=='missing_calibration_error': c['calibration'].pop('pose_reproj_error_px')
    if fault=='bad_calibration': c['calibration']['pose_reproj_error_px']=9
    if fault=='nan_calibration_error': c['calibration']['pose_reproj_error_px']=float('nan')
    if fault=='long_gap': t['timestamps_s']=[v+(1 if i>h else 0) for i,v in enumerate(t['timestamps_s'])]
    kept,audit=apply(c)
    assert wall in kept and not audit


def test_time_origin_and_pixel_scale_consistency():
    c=next(c for c in cases() if c['remove']); expected=apply(c)[0]
    c['track']['timestamps_s']=[v+10000 for v in c['track']['timestamps_s']]
    c['track']['width']/=2; c['track']['height']/=2
    for key in ['points','points_raw']:
        c['track'][key]=[None if p is None else [v/2 for v in p] for p in c['track'][key]]
    k=np.asarray(c['calibration']['camera_matrix']);k[:2]/=2
    c['calibration']['camera_matrix']=k.tolist();c['calibration']['pose_reproj_error_px']/=2
    assert apply(c)[0]==expected


def test_invalid_clock_raises():
    c=next(c for c in cases() if c['remove'])
    c['track']['timestamps_s'][1]=c['track']['timestamps_s'][0]
    with pytest.raises(ValueError,match='increase strictly'): apply(c)


@pytest.mark.parametrize('fault', ['rejected','airborne_launch','near_wall','different_suffix'])
def test_physics_disagreement_prevents_removal(monkeypatch,fault):
    import courtlens.pipeline.floor_apex as module
    original=module.fit_flight;count=0
    def fit(*args,**kwargs):
        nonlocal count
        result=original(*args,**kwargs);count+=1
        if fault=='rejected': result['reason']='ambiguous_depth'
        if fault=='airborne_launch': result['p0'][2]=1.
        if fault=='near_wall': result['points_3d'][0][0]=.5
        if fault=='different_suffix' and count==2:
            for p in result['points_3d']:p[1]+=.4
        return result
    monkeypatch.setattr(module,'fit_flight',fit)
    c=next(c for c in cases() if c['remove'])
    assert apply(c)==(c['events'],[])


def test_option_disabled_by_default():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_floor_apexes'].default is False


def test_tennis_does_not_use_wall_suppression():
    c=next(c for c in cases() if c['remove'])
    assert filter_floor_apexes(c['events'],c['track'],c['calibration'],get_spec('tennis'))==(c['events'],[])


@pytest.mark.parametrize('fault', [None,'missing_floor','changed_floor','changed_point',
    'unobserved','changed_clock','camera_cut','identity_cut','missing_support','other_contact'])
def test_activity_requires_current_observations_and_surviving_floor(fault):
    c=next(c for c in cases() if c['source_frame']==31406)
    events,audit=apply(c);f=c['frame'];h=audit[0]['floor_frame']
    assert floor_activity_frames(events,c['track'],audit)==[f]
    if fault=='missing_floor': events=[e for e in events if e['frame']!=h]
    if fault=='changed_floor': next(e for e in events if e['frame']==h)['type']='hit'
    if fault=='changed_point': c['track']['points_raw'][f][0]+=1
    if fault=='unobserved': c['track']['accepted'][f]=False
    if fault=='changed_clock': c['track']['timestamps_s']=[t+100 for t in c['track']['timestamps_s']]
    if fault=='camera_cut': c['track']['break_frames']=[f]
    if fault=='identity_cut': c['track']['identity_break_frames']=[f]
    if fault=='missing_support': audit[0].pop('observed_support')
    if fault=='other_contact': events.append(dict(frame=f-1,type='hit',confidence=.9))
    assert floor_activity_frames(events,c['track'],audit)==([f] if fault is None else [])


def test_floor_activity_alone_cannot_create_a_rally():
    from courtlens.pipeline.rallies import segment
    c=next(c for c in cases() if c['remove']);events,audit=apply(c)
    events=[e for e in events if e['type']!='hit']
    activity=floor_activity_frames(events,c['track'],audit)
    assert activity
    assert segment(c['track']['points'],events,c['track']['fps'],activity_frames=activity)==[]


def test_rally_stage_preserves_floor_confidence_for_activity(tmp_path,monkeypatch):
    from sqlmodel import SQLModel, create_engine
    from courtlens import config, db
    from courtlens.db.models import Event
    from courtlens.pipeline import rallies
    c=next(c for c in cases() if c['source_frame']==31406)
    events,audit=apply(c)
    engine=create_engine(f'sqlite:///{tmp_path}/activity.sqlite')
    monkeypatch.setattr(db,'engine',engine)
    monkeypatch.setattr(config,'CLIPS_DIR',tmp_path/'clips')
    SQLModel.metadata.create_all(engine)
    directory=config.clip_dir('activity');directory.mkdir(parents=True)
    (directory/'track.json').write_text(json.dumps(c['track']))
    (directory/'event_context.json').write_text(json.dumps({'floor_apexes':audit}))
    with db.session() as s:
        for e in events:
            s.add(Event(clip_id='activity',frame=e['frame'],type=e['type'],
                        confidence=e['confidence'],source=e.get('source','auto')))
        s.commit()
    seen=[];original=rallies.segment
    def segment(*args,**kwargs):
        seen.extend(kwargs['activity_frames'])
        return original(*args,**kwargs)
    monkeypatch.setattr(rallies,'segment',segment)
    try:
        rallies.run('activity',lambda _:None)
        assert seen==[c['frame']]
    finally:
        engine.dispose()
