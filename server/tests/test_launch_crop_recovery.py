"""Source-derived crop observations recover launches without replacing clean tracks."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.flight_stability import fit_with_launch_stability
from courtlens.pipeline.launch_crop_recovery import launch_crop, recover_launch_observations
from test_departure_observations import case as source_case


def case(index=0):
    source, selected, event, players = source_case(index)
    views = json.loads((Path(__file__).parent/'fixtures/amateur_launch_crop_views.json').read_text())['cases'][index]
    return source, selected, event, players, views


@pytest.mark.parametrize('index', range(6))
def test_real_launches_and_controls_change_only_corroborated_prefix_points(index):
    source, selected, event, players, views = case(index)
    original = deepcopy((source, selected, event, players, views))
    result = recover_launch_observations(source['track'], selected, event, players, source['stride'], views)
    expected = {0: 9, 1: 10, 3: 10}.get(index)
    if expected is None:
        assert result is None
    else:
        assert [r['frame'] for r in result['audit']['recovered']] == [expected]
        assert result['selection']['frames'][0] == expected
        assert result['selection']['frames'][-1] == selected['frames'][-1]
        assert result['selection']['contact_time_s'] == selected['contact_time_s']
        assert result['track']['accepted'] == source['track']['accepted']
        for f, (old, new) in enumerate(zip(source['track']['points_raw'], result['track']['points_raw'])):
            assert (old != new) == (f == expected)
        # Keep an actual middle-view observation, never a fitted/extrapolated centre.
        middle = next(v for p in views['predictions'] if p['frame'] == expected
                      for v in p['views'] if v['position'] == 1)
        assert result['track']['points_raw'][expected] == middle['crop'][0][:2]
    assert (source, selected, event, players, views) == original


@pytest.mark.parametrize('failure', [
    'missing_view', 'weak_view', 'nonfinite_view', 'invalid_confidence',
    'disagreeing_view', 'wrong_temporal_alignment', 'duplicate_position',
    'duplicate_frame', 'wrong_crop', 'wrong_hit', 'unobserved_prefix',
    'camera_boundary', 'identity_boundary', 'wrong_candidate', 'no_raw_points'])
def test_recovery_requires_actual_consistent_crop_evidence(failure):
    source, selected, event, players, views = case()
    track = source['track']; f = selected['frames'][0]
    target = next(p for p in views['predictions'] if p['frame'] == f)
    if failure == 'missing_view':
        target['views'].pop()
    elif failure == 'weak_view':
        target['views'][0]['crop'][0][2] = .49
    elif failure == 'nonfinite_view':
        target['views'][0]['crop'][0][0] = float('nan')
    elif failure == 'invalid_confidence':
        target['views'][0]['crop'][0][2] = 1.1
    elif failure == 'disagreeing_view':
        target['views'][0]['crop'][0][0] += 8
    elif failure == 'wrong_temporal_alignment':
        target['views'][0]['window_start'] += 1
    elif failure == 'duplicate_position':
        target['views'][0] = deepcopy(target['views'][1])
    elif failure == 'duplicate_frame':
        views['predictions'].append(deepcopy(target))
    elif failure == 'wrong_crop':
        views['crop'][0] += 1
    elif failure == 'wrong_hit':
        views['gap_frame'] += 1
    elif failure == 'unobserved_prefix':
        track['accepted'][f] = False
    elif failure in ('camera_boundary', 'identity_boundary'):
        track['break_frames' if failure == 'camera_boundary' else 'identity_break_frames'] = [source['hit_frame']]
    elif failure == 'wrong_candidate':
        for view in target['views']:
            view['crop'][0][:2] = track['points_raw'][f][:]
            view['crop'][0][2] = .99
    elif failure == 'no_raw_points':
        track.pop('points_raw')
    assert recover_launch_observations(track, selected, event, players, source['stride'], views) is None


@pytest.mark.parametrize('index,expected_speed', [(0, 65.909), (1, 40.401), (3, 37.994)])
def test_recovered_real_flight_has_a_supported_stability_check(index, expected_speed):
    source, selected, event, players, views = case(index)
    recovery = recover_launch_observations(source['track'], selected, event, players, source['stride'], views)
    result = fit_with_launch_stability(recovery['track'], recovery['selection'], source['calibration'], get_spec('padel'))
    assert result['speed_kmh'] == pytest.approx(expected_speed, abs=.03)
    assert result['launch_stability']['checked']
    assert result['launch_stability']['status'] == 'stable'
    assert len(result['launch_stability']['alternatives']) >= 1
    assert result['launch_stability']['spread_kmh'] < 3


def test_missing_frame_does_not_become_a_measurement_from_crop_confidence():
    source, selected, event, players, views = case(1)
    source['track']['accepted'][selected['frames'][1]] = False
    assert recover_launch_observations(source['track'], selected, event, players, source['stride'], views) is None


def test_unrecovered_overlap_stays_out_of_fit_even_with_one_confident_view():
    source, selected, event, players, views = case(3)
    result = recover_launch_observations(source['track'], selected, event, players, source['stride'], views)
    assert selected['frames'][0] not in result['selection']['frames']
    assert result['audit']['unrecovered'][0]['reason'] == 'insufficient_confident_temporal_views'


def test_crop_is_derived_from_original_contact_and_clamped_to_image():
    source, selected, _, _, views = case()
    track = source['track']
    assert launch_crop(track, selected['hit_frame']) == views['crop']
    track['points_raw'][selected['hit_frame']] = [0., 0.]
    assert launch_crop(track, selected['hit_frame']) == [0, 0, 640, 360]
    track['points_raw'][selected['hit_frame']] = [1920., 1080.]
    assert launch_crop(track, selected['hit_frame']) == [1280, 720, 640, 360]


def test_extra_reference_fields_have_no_effect_on_recovery():
    source, selected, event, players, views = case()
    before = recover_launch_observations(source['track'], selected, event, players, source['stride'], views)
    views['speed_kmh'] = 150
    views['reference_xy'] = [0., 0.]
    after = recover_launch_observations(source['track'], selected, event, players, source['stride'], views)
    assert before == after
