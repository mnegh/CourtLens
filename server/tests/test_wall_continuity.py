"""Guardrails for the experimental wall-apex veto; no 3D truth assumption."""
from copy import deepcopy
import inspect

import numpy as np
import pytest

from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes


def track(fps=25, width=1920):
    n=round(fps*2)+1
    t=(np.arange(n)-fps)/fps
    xy=np.column_stack([900+300*t, 400+500*t*t])*width/1920
    return dict(fps=fps, width=width, points=xy.tolist(), points_raw=xy.tolist(),
                accepted=[True]*n, segments=[[0,n-1]], break_frames=[])


def event(f=25, **kwargs):
    return dict(frame=f, type='wall_bounce', source='auto', confidence=.7, **kwargs)


@pytest.mark.parametrize('fps,width', [(25,1920),(50,1920),(25,960)])
def test_smooth_observed_apex_only_removes_wall(fps,width):
    tr=track(fps,width)
    events=[event(fps),dict(frame=fps,type='hit',source='auto',confidence=.7)]
    original=deepcopy((events,tr))
    kept,audit=filter_smooth_wall_apexes(events,tr)
    assert kept==events[1:]
    assert audit[0]['reason']=='smooth_observed_image_apex'
    assert audit[0]['relative_velocity_jump']<1e-10
    assert (events,tr)==original


@pytest.mark.parametrize('key,value', [('confidence',.85),('confidence',None),('confidence',float('nan')),('source','manual'),('source','human'),('type','floor_bounce'),('type','hit')])
def test_other_contacts_and_strong_or_reviewed_walls_survive(key,value):
    ev=event();ev[key]=value
    kept,audit=filter_smooth_wall_apexes([ev],track())
    assert len(kept)==1 and not audit


@pytest.mark.parametrize('defect', ['missing_mask','missing_point','unaccepted','cut','segment','nonfinite'])
def test_requires_complete_observed_support(defect):
    tr=track()
    if defect=='missing_mask':del tr['accepted']
    elif defect=='missing_point':tr['points_raw'][24]=None
    elif defect=='unaccepted':tr['accepted'][24]=False
    elif defect=='cut':tr['break_frames']=[25]
    elif defect=='segment':tr['segments']=[[0,24],[25,50]]
    elif defect=='nonfinite':tr['points_raw'][24][0]=float('nan')
    ev=event()
    assert filter_smooth_wall_apexes([ev],tr)==([ev],[])


@pytest.mark.parametrize('path', ['velocity_kink','floor_turn','horizontal_turn','stationary'])
def test_collision_like_and_non_apex_paths_survive(path):
    tr=track();xy=np.asarray(tr['points_raw']);t=(np.arange(len(xy))-25)/25
    if path=='velocity_kink':xy[:,0]+=250*np.maximum(t,0)
    elif path=='floor_turn':xy[:,1]=800-500*t*t
    elif path=='horizontal_turn':xy[:,0]=900-300*np.abs(t)
    elif path=='stationary':xy[:]=[900,400]
    tr['points_raw']=xy.tolist();ev=event()
    assert filter_smooth_wall_apexes([ev],tr)==([ev],[])


def test_experiment_is_disabled_by_default():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_wall_continuity'].default is False
