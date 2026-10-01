import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.foot_contact_windows import search_contact_window

CASES = json.loads((Path(__file__).parent/'fixtures/amateur_foot_paths.json').read_text())[:4]


def search(case, first=0):
    return search_contact_window(dict(frame=case['target_frame'], player_id='far_a'),
        case['candidates'], {int(k): v for k, v in case['players'].items()},
        first, len(case['candidates'])-1, case['width'], case['fps'], case['stride'])


@pytest.mark.parametrize('index,expected', [(0, False), (1, True), (2, True), (3, True)])
def test_actual_incoming_paths_and_occluded_or_ambiguous_controls(index, expected):
    case = CASES[index]; result = search(case)
    assert (result is not None) == expected
    if result:
        for f, point in result['selected'].items():
            if point is not None:
                assert any(c[:2] == point for c in case['candidates'][f])


def test_three_missing_contact_frames_remain_unobserved():
    case = CASES[2]; result = search(case); frame = case['target_frame']
    assert all(result['selected'][f] is None for f in range(frame-3, frame))
    assert all(f not in result['observed_frames'] for f in range(frame-3, frame))


def test_competing_weak_blobs_remain_uncertain_while_clear_incoming_path_is_retained():
    case = CASES[3]; result = search(case)
    ambiguous = 31533-case['source_start_frame']
    assert ambiguous in result['ambiguous_frames']
    assert result['selected'][ambiguous] is None
    assert 31531-case['source_start_frame'] in result['observed_frames']


@pytest.mark.parametrize('guard', ['cut', 'missing_pose', 'weak_incoming', 'missing_candidates'])
def test_insufficient_evidence_abstains(guard):
    case = copy.deepcopy(CASES[1]); frame = case['target_frame']; first = 0
    if guard == 'cut': first = frame-3
    if guard == 'missing_pose': case['players'] = {}
    if guard == 'weak_incoming':
        for row in case['candidates'][:frame-4]:
            for c in row: c[2] = min(c[2], .79)
    if guard == 'missing_candidates':
        for f in range(frame-5, frame): case['candidates'][f] = []
    assert search(case, first) is None


def test_source_inputs_are_not_mutated():
    case = copy.deepcopy(CASES[1]); frozen = copy.deepcopy(case)
    search(case)
    assert case == frozen


def test_half_resolution_preserves_observed_frames():
    case = copy.deepcopy(CASES[1]); expected = search(case)['observed_frames']
    case['width'] /= 2
    for row in case['candidates']:
        for c in row: c[:2] = [v/2 for v in c[:2]]
    for row in case['players'].values():
        for p in row:
            p['box'] = [v/2 for v in p['box']]
            for k in p['kps']: k[:2] = [v/2 for v in k[:2]]
    assert search(case)['observed_frames'] == expected
