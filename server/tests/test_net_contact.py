"""Calibrated net overlap alone must not split a free flight."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.flight_selection import select_flights
from courtlens.pipeline.net_contact import propose_net_contacts


CASES = json.loads((Path(__file__).parent/'fixtures/amateur_net_contacts.json').read_text())['cases']
SPEC = get_spec('padel')


def propose(case, events=()):
    return propose_net_contacts(case['track'],case['calibration'],SPEC,
        {int(k):v for k,v in case['players'].items()},case['stride'],events)


@pytest.mark.parametrize('case',CASES,ids=lambda c:f"{c['clip_id']}-{c['source_frame']}")
def test_reviewed_collision_and_racket_handling_smooth_or_uncertain_controls(case):
    original = deepcopy(case)
    proposals,audit = propose(case)
    assert [p['frame']+case['source_start_frame'] for p in proposals] == (
        [case['source_frame']] if case['expected_proposal'] else [])
    for row in audit:
        assert all(case['track']['accepted'][f] for f in row['observed_frames'])
    assert case == original


@pytest.mark.parametrize('missing',['calibration','poor_calibration','ball','accepted',
    'cut','identity','players','wrist','low_confidence','near_racket'])
def test_missing_or_conflicting_evidence_abstains(missing):
    case = deepcopy(CASES[0]); tr = case['track']; f=case['source_frame']-case['source_start_frame']
    if missing=='calibration':case['calibration']={}
    elif missing=='poor_calibration':case['calibration']['pose_reproj_error_px']=20
    elif missing=='ball':tr['points_raw'][f]=None
    elif missing=='accepted':tr['accepted']=[False]*len(tr['accepted'])
    elif missing=='cut':tr['break_frames']=[f]
    elif missing=='identity':tr['segments']=[[0,f-1],[f,len(tr['accepted'])-1]]
    elif missing=='players':case['players']={}
    else:
        for row in case['players'].values():
            for player in row:
                if missing=='wrist':player['kps']=[]
                elif missing=='low_confidence':player['conf']=.2
                elif missing=='near_racket':player['kps'][9]=[*tr['points_raw'][f],1]
    assert propose(case)[0]==[]


@pytest.mark.parametrize('source',['manual','confirmed','rejected','auto'])
def test_existing_contact_owns_its_neighborhood(source):
    case=deepcopy(CASES[0]);f=case['source_frame']-case['source_start_frame']
    events=[dict(frame=f,type='hit',source=source)];before=deepcopy(events)
    assert propose(case,events)[0]==[]
    assert events==before


def synthetic(fps,scale=1):
    case=deepcopy(CASES[0]);frame=fps;t=(np.arange(2*fps+1)-frame)/fps
    xy=np.array([900.,500.])+np.column_stack([
        np.where(t<0,-600*t,-180*t),np.where(t<0,-120*t,80*t)+400*t*t])
    xy*=scale
    case['track']=dict(fps=fps,width=1920*scale,points_raw=xy.tolist(),points=xy.tolist(),
        accepted=[True]*len(t),segments=[[0,len(t)-1]],break_frames=[])
    k=np.array(case['calibration']['camera_matrix']);k[:2]*=scale;case['calibration']['camera_matrix']=k.tolist()
    ps=[dict(conf=.9,box=[x*scale,100*scale,(x+100)*scale,400*scale],
             kps=[[0,0,0]]*9+[[x*scale,250*scale,.9]]*2) for x in [200,1400,1800]]
    case['players']={str(g):deepcopy(ps) for g in range(len(t))};case['stride']=1
    return case,frame


@pytest.mark.parametrize('fps,scale',[(25,1),(50,1),(25,.5),(50,.5)])
def test_observed_impulse_scales_with_frame_rate_and_resolution(fps,scale):
    case,frame=synthetic(fps,scale)
    proposals,_=propose(case)
    assert len(proposals)==1 and abs(proposals[0]['frame']-frame)<=1


@pytest.mark.parametrize('fps',[25,50])
def test_smooth_flight_apex_overlapping_net_is_not_a_contact(fps):
    case,frame=synthetic(fps);t=(np.arange(2*fps+1)-frame)/fps
    case['track']['points_raw']=np.column_stack([900-350*t,500+500*t*t]).tolist()
    assert propose(case)[0]==[]


def test_net_boundary_keeps_selected_observations_strictly_before_impact():
    case,frame=synthetic(25)
    net,_=propose(case)
    hit=dict(frame=frame-12,type='hit',source='auto')
    selected=select_flights(case['track'],[hit]+net)[0]
    assert selected['reason'] is None
    assert selected['next_event']['type']=='net_contact'
    assert max(selected['frames']) < net[0]['frame']-1
