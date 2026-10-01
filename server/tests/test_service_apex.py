"""Source service flights, abstentions and changed-evidence controls."""
from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.service_apex import filter_service_apexes


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_service_flight_apex.json').read_text())['cases']


def apply(c):
    return filter_service_apexes(c['events'],c['track'],c['raw_candidates'],
        {int(k):v for k,v in c['players'].items()},c['stride'],c['calibration'],get_spec('padel'),c['proposals'])


@pytest.mark.parametrize('c',cases(),ids=lambda c:f"{c['clip_id']}_{c['source_frame']}")
def test_source_candidates_and_geometric_abstentions(c):
    original=deepcopy(c);kept,audit=apply(c)
    assert c==original
    target=next(e for e in c['events'] if e['frame']==c['frame'])
    assert (target not in kept)==c['remove']
    assert bool(audit)==c['remove']
    if c['remove']:
        assert kept==[e for e in c['events'] if e is not target]
        assert len(audit)==1 and audit[0]['result']['launch_stability']['status']=='stable'
        assert len(audit[0]['geometry_checks'])>=2
        assert min(g['nearest_wall_m'] for g in audit[0]['geometry_checks'])>=1
        assert audit[0]['max_path_difference_m']<=.5


@pytest.mark.parametrize('index',[1,5])
@pytest.mark.parametrize('fault',['manual_wall','strong_wall','manual_hit','missing_launch',
    'no_pose','missing_flight','camera_cut','identity_cut','neighbor','same_frame_contact',
    'poor_calibration','missing_camera','nonfinite_ball','changed_launch'])
def test_conflicting_evidence_preserves_wall(index,fault):
    c=cases()[index];assert c['remove'];f,h=c['frame'],c['launch_frame'];t=c['track']
    wall=next(e for e in c['events'] if e['frame']==f)
    hit=next(e for e in c['events'] if e['frame']==h)
    if fault=='manual_wall':wall['source']='manual'
    if fault=='strong_wall':wall['confidence']=.9
    if fault=='manual_hit':hit['source']='manual'
    if fault=='missing_launch':c['events'].remove(hit)
    if fault=='no_pose':c['players']={}
    if fault=='missing_flight':t['accepted'][f-1]=False
    if fault=='camera_cut':t['break_frames']=[h+1]
    if fault=='identity_cut':t['identity_break_frames']=[f+1]
    if fault in ['neighbor','same_frame_contact']:
        c['events'].append(dict(frame=f+1 if fault=='neighbor' else f,type='hit',source='auto'))
    if fault=='poor_calibration':c['calibration']['pose_reproj_error_px']=15
    if fault=='missing_camera':c['calibration']['camera_matrix']=None
    if fault=='nonfinite_ball':t['points_raw'][f][0]=float('nan')
    if fault=='changed_launch':t['points_raw'][h][0]+=100
    kept,audit=apply(c)
    assert wall in kept and not audit


def test_service_feed_is_rechecked_for_boundary_launch():
    c=cases()[-1];c['raw_candidates']=None
    assert apply(c)==(c['events'],[])


def test_input_event_order_does_not_change_decision():
    c=cases()[1];expected=apply(c)[1];c['events'].reverse()
    assert apply(c)[1]==expected


def test_new_option_is_disabled_by_default():
    from courtlens.pipeline.events import run
    assert inspect.signature(run).parameters['experimental_service_apexes'].default is False
