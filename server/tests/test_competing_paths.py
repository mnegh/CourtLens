import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.competing_paths import split_competing_paths


@pytest.mark.parametrize('case', json.loads((Path(__file__).parent/'fixtures/amateur_competing_paths.json').read_text()),
                         ids=lambda c:f"{c['clip_id']}_{c['source_start_frame']+c['gap']}")
def test_source_reviewed_balls_and_yellow_racket_controls(case):
    points = [None if p is None else np.asarray(p) for p in case['points']]
    _, audit = split_competing_paths(points, case['segments'], case['candidates'],
        case['width'], case['fps'], pframes={int(k):v for k,v in case['players'].items()},
        stride=case['stride'])
    row = next(r for r in audit if r['frame'] == case['gap'])
    assert row['action'] == case['expected_action']


def scene(fps=25, scale=1):
    radius = max(3, round(.12*fps)); gap = 3*radius
    points, candidates = [], []
    for f in range(6*radius+1):
        t = (f-gap)/fps
        new = np.array([800+120*t, 400+200*t*t])*scale
        old = new+np.array([100, 120])*scale
        points.append(None if f == gap else old if f < gap else new)
        candidates.append([[*new, .9], [*old, .7]])
    return points, [[0, len(points)-1]], candidates, gap, radius


@pytest.mark.parametrize('fps,scale', [(25,1), (50,1), (60,.5)])
def test_parallel_observed_path_replaces_wrong_object_and_splits_identity(fps, scale):
    points, spans, candidates, gap, radius = scene(fps, scale)
    spans, audit = split_competing_paths(points, spans, candidates, 1920*scale, fps)
    assert spans == [[0, gap-radius-1], [gap-radius, len(points)-1]]
    assert len(audit) == 1
    for f in range(gap-radius, gap+1):
        assert np.allclose(points[f], candidates[f][0][:2])


@pytest.mark.parametrize('guard', ['weak', 'ambiguous', 'missing', 'second_gap',
                                  'outgoing_weak', 'same_object', 'bad_fit', 'boundary'])
def test_abstains_without_unique_parallel_observations(guard):
    points, spans, candidates, gap, radius = scene()
    if guard == 'weak': candidates[gap-1][0][2] = .79
    if guard == 'ambiguous': candidates[gap-1].append(list(candidates[gap-1][0]))
    if guard == 'missing': candidates[gap-1] = []
    if guard == 'second_gap': points[gap-1] = None
    if guard == 'outgoing_weak': candidates[gap+1][0][2] = .79
    if guard == 'same_object': points[gap-1] = np.array(candidates[gap-1][0][:2])
    if guard == 'bad_fit': candidates[gap-1][0][1] += 20
    if guard == 'boundary': spans = [[0,gap-1],[gap+1,len(points)-1]]
    frozen = copy.deepcopy(points)
    result, audit = split_competing_paths(points, spans, candidates, 1920, 25)
    assert result == spans and audit == []
    assert all(a is b is None or a is not None and b is not None and np.array_equal(a,b)
               for a,b in zip(points,frozen))


@pytest.mark.parametrize('confidence,expect_veto', [(.9, True), (.6, False)])
def test_unassigned_visible_player_can_veto_a_racket_path(confidence, expect_veto):
    points, spans, candidates, gap, radius = scene()
    poses = {}
    for f in range(0,len(points),3):
        xy = candidates[f][0][:2]
        poses[f] = [dict(box=[700,300,900,500], conf=confidence,
                        kps=[[0,0,0]]*9+[[*xy,.9],[*xy,.9]])]
    frozen = copy.deepcopy(points)
    result, audit = split_competing_paths(points, spans, candidates, 1920, 25,
                                         pframes=poses, stride=3)
    assert len(audit) == 1
    assert (audit[0]['action'] == 'retained') == expect_veto
    if expect_veto:
        assert result == spans and all(a is b is None or np.array_equal(a,b)
                                      for a,b in zip(points,frozen))
