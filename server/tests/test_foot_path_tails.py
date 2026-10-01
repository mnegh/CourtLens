import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.foot_path_tails import continue_path, extend_foot_tails


def scene():
    true = [[100+5*f, 100.] for f in range(30)]
    points = [np.asarray(p if f <= 4 or f >= 11 else [p[0],250.]) for f,p in enumerate(true)]
    candidates = [[[ *p,.9], [p[0],250.,.99]] for p in true]
    return points,candidates


def test_source_tail_recovers_ball_and_keeps_absent_detections_missing():
    c=json.loads((Path(__file__).parent/'fixtures/amateur_foot_tail.json').read_text())
    result=continue_path(c['points'],c['candidates'],c['anchors'],len(c['points'])-1,c['width'],c['fps'])
    assert result['rejoined'] and result['end_frame']==c['expected_rejoin']
    assert all(result['selected'][f] is None for f in [5,6,7])
    for f,xy in result['selected'].items():
        if xy is not None: assert any(xy==candidate[:2] for candidate in c['candidates'][f])
    assert result['selected'][8][1] < 500  # actual ball, not the shoe near y=720


@pytest.mark.parametrize('fps,scale', [(25,1),(50,1),(60,.5)])
def test_rejoins_only_after_three_consecutive_observations(fps,scale):
    points,candidates=scene();points=[p*scale for p in points]
    for row in candidates:
        for c in row:c[:2]=[v*scale for v in c[:2]]
    result=continue_path(points,candidates,[2,3,4],29,1920*scale,fps)
    assert result['rejoined'] and result['end_frame']==13


def test_missing_old_point_resets_reconnection_agreement():
    points,candidates=scene();points[12]=None
    result=continue_path(points,candidates,[2,3,4],29,1920,25)
    assert result['rejoined'] and result['end_frame']==15


def test_short_gap_never_accepts_the_distant_shoe():
    points,candidates=scene()
    for f in [6,7,8]:candidates[f]=[candidates[f][1]]
    result=continue_path(points,candidates,[2,3,4],29,1920,25)
    assert result['rejoined']
    assert all(result['selected'][f] is None for f in [6,7,8])


def test_failed_reacquisition_splits_identity_before_untouched_tail():
    points,candidates=scene();frozen=copy.deepcopy(points)
    for f in range(5,30):candidates[f]=[candidates[f][1]]
    spans,audit=extend_foot_tails(points,[[0,29]],[dict(frame=0,strong_support_frames=[2,3,4])],candidates,1920,25)
    assert not audit[0]['rejoined']
    boundary=audit[0]['identity_boundary']
    assert spans==[[0,boundary-1],[boundary,29]]
    assert all(points[f] is None for f in range(5,boundary))
    assert all(np.array_equal(points[f],frozen[f]) for f in range(boundary,30))


def test_never_searches_across_existing_segment_boundary():
    points,candidates=scene()
    spans,audit=extend_foot_tails(points,[[0,7],[8,29]],[dict(frame=0,strong_support_frames=[2,3,4])],candidates,1920,25)
    assert spans==[[0,7],[8,29]] and audit[0]['end_frame']==7


def test_ambiguous_terminal_observation_cannot_establish_reconnection():
    points,candidates=scene()
    # Same motion support and comparable confidence on two distinct locations.
    candidates[13].append([candidates[13][0][0],109.,.99])
    result=continue_path(points,candidates,[2,3,4],29,1920,25)
    assert 13 in result['ambiguous_frames']
    assert result['selected'][13] is None and not result['rejoined']


def test_candidate_input_is_unchanged():
    points,candidates=scene();frozen=copy.deepcopy(candidates)
    continue_path(points,candidates,[2,3,4],29,1920,25)
    assert candidates==frozen
