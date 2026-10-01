import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.player_reach_context import (
    inferred_feet_at, player_reach_context, reach_region_excess,
)

SPEC = get_spec('padel')
CASES = json.loads((Path(__file__).parent/'fixtures/amateur_player_reach.json').read_text())['cases']


def source(case):
    return {int(k): copy.deepcopy(v) for k, v in case['pframes'].items()}


def call(case, frames=None, **kwargs):
    return player_reach_context(source(case) if frames is None else frames,
        case['timestamps'], case['time_interval'], case['player_id'], SPEC, **kwargs)


@pytest.mark.parametrize('case', CASES, ids=lambda c: str(c['start_frame']))
def test_source_context_and_input_immutability(case):
    frames = source(case)
    saved = copy.deepcopy(frames)
    result = call(case, frames)
    assert frames == saved
    assert (result is not None) == case['expected_supported']
    if result is not None:
        assert result['event_type'] is result['metric_speed_kmh'] is None
        assert result['source'] == 'observed_player_region_context'
        for f, index, xy in zip(result['frames'], result['detection_indices'], result['feet_court']):
            assert xy == frames[f][index]['feet_court']
        assert result['time_interval'] == case['time_interval']


@pytest.mark.parametrize('mutation', [
    'empty', 'missing_key', 'weak_person', 'weak_left_ankle', 'weak_right_ankle',
    'id_swap', 'duplicate_id', 'overlapping_competitor', 'nan_feet', 'off_court',
    'jump', 'bad_box', 'bad_pose', 'negative_peak', 'malformed_row',
])
def test_bad_interior_context_abstains_without_skipping(mutation):
    case = CASES[0]
    frames = source(case)
    f = call(case)['frames'][2]
    p = next(p for p in frames[f] if p['pid'] == case['player_id'])
    if mutation == 'empty':
        frames[f] = []
    elif mutation == 'missing_key':
        del frames[f]
    elif mutation == 'weak_person':
        p['conf'] = .699
    elif mutation.startswith('weak_'):
        p['kps'][15 if mutation == 'weak_left_ankle' else 16][2] = .699
    elif mutation == 'id_swap':
        p['pid'] = 'another_player'
    elif mutation == 'duplicate_id':
        frames[f].append(copy.deepcopy(p))
    elif mutation == 'overlapping_competitor':
        q = copy.deepcopy(p)
        q['pid'] = 'other'
        frames[f].append(q)
    elif mutation == 'nan_feet':
        p['feet_court'][0] = float('nan')
    elif mutation == 'off_court':
        p['feet_court'][1] = 21.
    elif mutation == 'jump':
        p['feet_court'][1] -= 5.
    elif mutation == 'bad_box':
        p['box'][2] = p['box'][0]
    elif mutation == 'bad_pose':
        p['kps'].pop()
    elif mutation == 'negative_peak':
        p['kps'][0][2] = -.1
    elif mutation == 'malformed_row':
        frames[f] = None
    assert call(case, frames) is None


def test_native_heatmap_peaks_above_one_are_not_probabilities():
    case = CASES[0]
    frames = source(case)
    for people in frames.values():
        p = next(p for p in people if p['pid'] == case['player_id'])
        p['kps'][15][2] = 1.07
        p['kps'][16][2] = 1.03
        # Foot context is allowed without a usable wrist, but does not assert
        # racket support. That remains a separate downstream condition.
        p['kps'][9][2] = p['kps'][10][2] = .2
    assert call(case, frames) is not None


@pytest.mark.parametrize('cut_offset', [1, 3, 6])
def test_cuts_inside_bracketed_samples_abstain(cut_offset):
    case = CASES[0]
    result = call(case)
    assert call(case, break_frames=[result['frames'][0]+cut_offset]) is None


def test_association_is_bidirectional():
    case = CASES[0]
    frames = source(case)
    first = call(case)['frames'][0]
    target = next(p for p in frames[first] if p['pid'] == case['player_id'])
    competitor = copy.deepcopy(target)
    competitor['pid'] = 'other'
    frames[first].append(competitor)
    assert call(case, frames) is None


def test_region_has_no_attraction_to_its_center_and_no_extrapolation():
    c = call(CASES[0])
    t = sum(c['time_interval'])/2
    feet = inferred_feet_at(c, t)
    assert reach_region_excess(c, t, feet, 1.5) == 0
    assert reach_region_excess(c, t, feet+[.9, 0], 1.5) == 0
    assert reach_region_excess(c, t, feet+[2, 0], 1.5) == pytest.approx(.5)
    for t in [c['time_interval'][0]-1e-9, c['time_interval'][1]+1e-9, float('nan')]:
        with pytest.raises(ValueError):
            inferred_feet_at(c, t)


def test_timestamp_origin_does_not_change_geometry():
    case = copy.deepcopy(CASES[0])
    old = call(case)
    case['timestamps'] = [t+1000 for t in case['timestamps']]
    case['time_interval'] = [t+1000 for t in case['time_interval']]
    new = call(case)
    assert old['frames'] == new['frames']
    t = sum(old['time_interval'])/2
    np.testing.assert_allclose(inferred_feet_at(old, t), inferred_feet_at(new, t+1000), atol=1e-10)


@pytest.mark.parametrize('bad', [float('nan'), -1., 0.])
def test_invalid_radius_is_a_configuration_error(bad):
    c = call(CASES[0])
    with pytest.raises(ValueError):
        reach_region_excess(c, c['time_interval'][0], [4, 17], bad)


def test_missing_endpoint_cannot_extrapolate():
    case = CASES[0]
    frames = source(case)
    del frames[min(frames)]
    assert call(case, frames) is None


def test_invalid_keys_and_clocks():
    case = CASES[0]
    assert call(case, {'bad': []}) is None
    bad = copy.deepcopy(case)
    bad['timestamps'][2] = bad['timestamps'][1]
    with pytest.raises(ValueError):
        call(bad)
    bad = copy.deepcopy(case)
    bad['time_interval'].reverse()
    with pytest.raises(ValueError):
        call(bad)
