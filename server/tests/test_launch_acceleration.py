"""Observed acceleration must beat weak racket blobs without invented points."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.tracking import _acceleration_path, build_track


CASE = json.loads((Path(__file__).parent/'fixtures/amateur_launch_acceleration.json').read_text())


def test_source_reviewed_launch_uses_visible_ball_not_racket_blob():
    original = deepcopy(CASE)
    audit = []
    _, _, accepted, raw = build_track(CASE['candidates'], CASE['width'], CASE['fps'], association_audit=audit)
    ball = CASE['reviewed_balls'][0]
    frame = ball['frame']-CASE['first_frame']
    assert accepted[frame]
    assert np.linalg.norm(raw[frame]-ball['xy']) <= ball['tolerance_px']
    assert any(r['frame']==frame and r['reason']=='strong_observed_acceleration_sequence' for r in audit)
    assert CASE == original


@pytest.mark.parametrize('scale,fscale', [(1,1),(.5,1),(1,2),(.5,2)])
def test_acceleration_evidence_scales_with_resolution_and_sample_rate(scale,fscale):
    cs, points, best = sequence(scale,fscale)
    result = _acceleration_path(cs,3,points,best,scale,fscale)
    assert result is not None
    np.testing.assert_allclose(result[0],cs[3][0][:2])
    assert len(result[2]) == 5*fscale


def sequence(scale=1,fscale=1):
    anchor=np.array([900.,700.])*scale
    incoming=np.array([-10.,-14.])*scale/fscale
    points=[anchor-2*incoming,anchor-incoming,anchor]
    cs=[[[*p,.95]] for p in points]
    for i in range(1,5*fscale+1):
        ball=anchor+np.array([-60.,-80.])*scale*i/fscale
        cs.append([[*ball,.95]])
        points.append(None)
    return cs,points,(0,anchor+incoming,.25)


@pytest.mark.parametrize('change',['weak_future','missing_future','faint_anchor',
    'missing_anchor','ambiguous_branch','disconnected','strong_local','slow_flight'])
def test_ambiguous_or_incomplete_launch_keeps_normal_association(change):
    cs,points,best=sequence()
    if change=='weak_future': cs[5][0][2]=.6
    elif change=='missing_future': cs[5]=[]
    elif change=='faint_anchor': cs[2][0][2]=.4
    elif change=='missing_anchor': points[2]=None
    elif change=='ambiguous_branch': cs[3].append([870.,650.,.8])
    elif change=='disconnected':
        for row in cs[3:]: row[0][0]+=100
    elif change=='strong_local': best=(0,best[1],.8)
    elif change=='slow_flight':
        for i,row in enumerate(cs[3:],1): row[0][:2]=points[2]+np.array([-10.,-14.])*i
    assert _acceleration_path(cs,3,points,best,1,1) is None


def test_cut_cannot_supply_future_acceleration_evidence():
    frame=32648-CASE['first_frame'];audit=[]
    build_track(CASE['candidates'],CASE['width'],CASE['fps'],[frame+2],audit)
    assert not any(r['frame']==frame and r['reason']=='strong_observed_acceleration_sequence' for r in audit)
