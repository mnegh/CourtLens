"""Persistent curved flight can disambiguate a short racket-area branch."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.tracking import _curved_launch_path, build_track


CASES=json.loads((Path(__file__).parent/'fixtures/amateur_curved_launch.json').read_text())['cases']


@pytest.mark.parametrize('case',CASES,ids=lambda c:f"{c['clip_id']}-{c['source_frame']}")
def test_reviewed_launches_and_competing_candidate_controls(case):
    original=deepcopy(case);audit=[]
    _,_,accepted,raw=build_track(case['candidates'],case['width'],case['fps'],association_audit=audit)
    launches=[r for r in audit if r['reason']=='persistent_observed_curved_launch']
    expected=[case['source_frame']-case['first_frame']] if case['expected_launch'] else []
    assert [r['frame'] for r in launches] == expected
    for ball in case['reviewed_balls']:
        f=ball['frame']-case['first_frame']
        assert accepted[f]
        assert np.linalg.norm(raw[f]-ball['xy']) <= ball['tolerance_px']
    assert case==original


def sequence(scale=1,fscale=1):
    anchor=np.array([1000.,800.])*scale
    incoming=np.array([-10.,10.])*scale
    points=[anchor-2*incoming/fscale,anchor-incoming/fscale,anchor]
    cs=[[[*p,.95]] for p in points]
    # Impact occurs between observations; outgoing projection is curved.
    impact=.3/fscale;velocity=np.array([-60.,-80.])*scale;curve=np.array([3.,4.])*scale
    intercept=anchor+incoming*impact-velocity*impact-curve*impact**2
    for i in range(1,7*fscale+1):
        t=i/fscale;xy=intercept+velocity*t+curve*t*t
        cs.append([[*xy,.95]]);points.append(None)
    return cs,points,(0,anchor+incoming/fscale,.6)


@pytest.mark.parametrize('scale,fscale',[(1,1),(.5,1),(1,2),(.5,2)])
def test_between_frame_contact_and_curved_flight_scale_with_video(scale,fscale):
    cs,points,best=sequence(scale,fscale)
    result=_curved_launch_path(cs,3,points,best,scale,fscale)
    assert result is not None
    np.testing.assert_allclose(result[0],cs[3][0][:2])
    assert len(result[2])==7*fscale


@pytest.mark.parametrize('change',['weak_future','missing_future','missing_anchor',
    'faint_anchor','disconnected','persistent_competitor','strong_local','smooth_motion'])
def test_missing_or_ambiguous_evidence_does_not_replace_the_local_choice(change):
    cs,points,best=sequence()
    if change=='weak_future':cs[7][0][2]=.6
    elif change=='missing_future':cs[7]=[]
    elif change=='missing_anchor':points[2]=None
    elif change=='faint_anchor':cs[2][0][2]=.4
    elif change=='disconnected':
        for row in cs[3:]:row[0][0]+=100
    elif change=='persistent_competitor':cs[7].append([1050.,800.,.8])
    elif change=='strong_local':best=(0,best[1],.9)
    elif change=='smooth_motion':
        for i,row in enumerate(cs[3:],1):row[0][:2]=points[2]+np.array([-10.,10.])*i
    assert _curved_launch_path(cs,3,points,best,1,1) is None


@pytest.mark.parametrize('case',[c for c in CASES if c['expected_launch']],ids=lambda c:str(c['source_frame']))
def test_cut_blocks_future_launch_support(case):
    f=case['source_frame']-case['first_frame'];audit=[]
    build_track(case['candidates'],case['width'],case['fps'],[f+2],audit)
    assert not any(r['frame']==f and r['reason']=='persistent_observed_curved_launch' for r in audit)
