import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.foot_paths import recover_foot_paths


CASES = json.loads((Path(__file__).parent/'fixtures/amateur_foot_paths.json').read_text())


def run(case):
    points = [None if p is None else np.asarray(p, float) for p in case['points']]
    spans, audit = recover_foot_paths(points, case['segments'], case['candidates'],
        case['width'], case['fps'], {int(k): v for k, v in case['players'].items()},
        stride=case['stride'])
    return points, spans, audit


@pytest.mark.parametrize('case', CASES,
    ids=lambda c: f"{c['clip_id']}_{c['source_start_frame']+c['target_frame']}")
def test_source_paths_and_low_ball_controls(case):
    points, spans, audit = run(case)
    assert any(r['frame'] == case['target_frame'] for r in audit) == case['expected']
    for row in audit:
        boundary = row['boundary_frame']
        assert any(end == boundary-1 for _, end in spans)
        assert any(start == boundary for start, _ in spans)
        for frame in row['replacement_frames']:
            assert any(np.array_equal(points[frame], c[:2]) for c in case['candidates'][frame])
    changed = {f for row in audit for f in row['replacement_frames']}
    for f, original in enumerate(case['points']):
        if f not in changed:
            assert points[f] is None if original is None else np.array_equal(points[f], original)


@pytest.mark.parametrize('guard', ['missing_pose', 'weak_ankle', 'unassigned',
    'missing_observation', 'weak_branch', 'no_departure', 'cut'])
def test_abstains_without_complete_identity_evidence(guard):
    case = copy.deepcopy(CASES[0]); frame = case['target_frame']
    if guard == 'missing_pose': case['players'] = {}
    if guard in ('weak_ankle', 'unassigned', 'no_departure'):
        for players in case['players'].values():
            for p in players:
                if guard == 'weak_ankle':
                    for ankle in p['kps'][15:17]: ankle[2] = .1
                if guard == 'unassigned': p.pop('pid', None)
                if guard == 'no_departure':
                    for wrist in p['kps'][9:11]: wrist[2] = .1
    if guard == 'missing_observation': case['points'][frame-1] = None
    if guard == 'weak_branch': case['candidates'][frame][0][2] = .79
    if guard == 'cut': case['segments'] = [[0, frame-1], [frame, len(case['points'])-1]]
    points, spans, audit = run(case)
    assert audit == [] and spans == case['segments']


def test_ambiguous_backward_candidates_are_not_invented_or_arbitrarily_selected():
    case = copy.deepcopy(CASES[0]); frame = case['target_frame']
    case['candidates'][frame-1] *= 2
    points, _, audit = run(case)
    assert len(audit) == 1
    assert audit[0]['boundary_frame'] == frame
    assert audit[0]['backward_support_frames'] == []
    assert np.array_equal(points[frame-1], case['points'][frame-1])


def test_resolution_scaling_preserves_source_decision():
    case = copy.deepcopy(CASES[0]); case['width'] /= 2
    for point in case['points']:
        if point is not None: point[:] = [v/2 for v in point]
    for candidates in case['candidates']:
        for c in candidates: c[:2] = [v/2 for v in c[:2]]
    for players in case['players'].values():
        for p in players:
            p['box'] = [v/2 for v in p['box']]
            for kp in p['kps']: kp[:2] = [v/2 for v in kp[:2]]
    _, _, audit = run(case)
    assert len(audit) == 1 and audit[0]['frame'] == case['target_frame']
