import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.temporal_crop_repair import repair_stale_triplets

CASES = json.loads((Path(__file__).parent/'fixtures/amateur_temporal_crop.json').read_text())


def run(c):
    points = [np.asarray(p) if ok else None
              for p, ok in zip(c['track']['points_raw'], c['track']['accepted'])]
    result = repair_stale_triplets(points, c['track'], c['case'])
    return result, points


def test_visible_forehand_ball_is_recovered_and_unsupported_stale_point_masked():
    c = copy.deepcopy(CASES[0]); before = copy.deepcopy(c)
    rows, points = run(c); lo = c['source_start_frame']
    assert len(rows) == 1
    assert np.linalg.norm(points[9838-lo]-[1317, 606]) < 5
    assert points[9839-lo] is None
    for f, (p, ok) in enumerate(zip(c['track']['points_raw'], c['track']['accepted'])):
        if f in (9838-lo, 9839-lo):
            continue
        assert (points[f] is None) == (not ok)
        if ok:
            np.testing.assert_array_equal(points[f], p)
    assert c == before
    assert repair_stale_triplets(points, c['track'], c['case']) == []


@pytest.mark.parametrize('case', CASES[1:])
def test_reviewed_dead_ball_controls_do_not_jump_to_another_crop_object(case):
    assert run(copy.deepcopy(case))[0] == []


@pytest.mark.parametrize('guard', [
    'missing_view', 'duplicate_view', 'misaligned_view', 'weak', 'disagreement',
    'wrong_anchor', 'weak_anchor', 'still_stationary', 'cut', 'identity', 'no_identity', 'edge', 'speed',
])
def test_unsupported_recovery_abstains(guard):
    c = copy.deepcopy(CASES[0]); lo = c['source_start_frame']; f = 9838-lo
    rows = {p['frame']: p for p in c['case']['predictions']}
    views = rows[f]['views']; t = c['track']
    if guard == 'missing_view': views.pop()
    if guard == 'duplicate_view': views[0] = copy.deepcopy(views[1])
    if guard == 'misaligned_view': views[0]['window_start'] += 1
    if guard == 'weak': views[0]['crop'][0][2] = .49
    if guard == 'disagreement': views[0]['crop'][0][0] += 8
    if guard == 'wrong_anchor':
        for v in rows[f-1]['views']: v['crop'][0][0] += 20
    if guard == 'weak_anchor': rows[f-1]['views'][0]['crop'][0][2] = .29
    if guard == 'still_stationary':
        for v in views: v['crop'][0][:2] = t['points_raw'][f-1][:]
    if guard == 'cut': t['break_frames'] = [f]
    if guard == 'identity': t['identity_break_frames'] = [f]
    if guard == 'no_identity': t['segments'] = []
    if guard == 'edge': c['case']['crop'] = [1310, 270, 600, 540]
    if guard == 'speed':
        for v in views: v['crop'][0][0] += 150
    assert run(c)[0] == []


def test_tail_supported_by_two_views_is_preserved():
    c = copy.deepcopy(CASES[0]); lo = c['source_start_frame']; f = 9839-lo
    row = next(p for p in c['case']['predictions'] if p['frame'] == f)
    for v in row['views']:
        v['crop'].append(c['track']['points_raw'][f]+[.4])
    rows, points = run(c)
    assert len(rows) == 1
    np.testing.assert_array_equal(points[f], c['track']['points_raw'][f])
