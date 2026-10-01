"""Recovered observations must not erase unresolved launch exclusions on replay."""
from copy import deepcopy

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.launch_crop_context import (
    fit_with_crop_context, recovery_context, revalidate)
from courtlens.pipeline.launch_crop_recovery import recover_launch_observations
from test_launch_crop_recovery import case


def prepared(index):
    source, selected, event, players, views = case(index)
    recovery = recover_launch_observations(source['track'], selected, event, players,
                                           source['stride'], views)
    track = recovery['track']
    context = recovery_context(selected, views, recovery)
    track['launch_crop_context'] = [context]
    return source, selected, event, players, track, context, recovery


@pytest.mark.parametrize('index,speed', [(0, 65.909), (1, 40.401), (3, 37.994)])
def test_real_replay_retains_repaired_points_and_unresolved_exclusions(index, speed):
    source, selected, event, players, track, context, recovery = prepared(index)
    original = deepcopy(track)
    result = fit_with_crop_context(track, selected, event, players, source['stride'],
                                   source['calibration'], get_spec('padel'))
    assert result['result']['speed_kmh'] == pytest.approx(speed, abs=.03)
    assert result['result']['launch_stability']['status'] == 'stable'
    assert result['selection'] == recovery['selection']
    unresolved = {r['frame'] for r in context['audit']['unrecovered']}
    assert unresolved.isdisjoint(result['selection']['frames'])
    assert track == original


@pytest.mark.parametrize('failure', [
    'changed_recovered_point', 'changed_unrecovered_point', 'changed_tail',
    'changed_previous_point', 'changed_detection', 'changed_contact',
    'changed_player', 'identity_cut', 'missing_observation', 'duplicate_context'])
def test_changed_evidence_withholds_instead_of_silently_reusing_rejected_points(failure):
    source, selected, event, players, track, context, recovery = prepared(1)
    recovered = context['audit']['recovered'][0]['frame']
    if failure == 'changed_recovered_point':
        track['points_raw'][recovered][0] += 1
    elif failure == 'changed_unrecovered_point':
        track['points_raw'][context['audit']['unrecovered'][0]['frame']][0] += 1
    elif failure == 'changed_tail':
        track['points_raw'][selected['frames'][-1]][0] += 1
    elif failure == 'changed_previous_point':
        context['audit']['recovered'][0]['previous_xy'][0] += 1
    elif failure == 'changed_detection':
        context['case']['predictions'] = []
    elif failure == 'changed_contact':
        event['frame'] += 1
    elif failure == 'changed_player':
        event['player_id'] = 'different_player'
    elif failure == 'identity_cut':
        track['identity_break_frames'] = [recovered]
    elif failure == 'missing_observation':
        track['accepted'][recovered] = False
    else:
        track['launch_crop_context'].append(deepcopy(context))
    result = fit_with_crop_context(track, selected, event, players, source['stride'],
                                   source['calibration'], get_spec('padel'))
    assert result['result']['speed_kmh'] is None
    assert result['result']['reason'] == 'stale_launch_crop_context'


def test_event_window_change_cannot_reuse_cached_selection():
    source, selected, event, players, track, context, _ = prepared(0)
    selected['frames'].pop()
    assert revalidate(track, selected, event, players, source['stride'], context) is None


def test_later_contact_timing_does_not_invalidate_unchanged_duration_limited_flight():
    source, selected, event, players, track, context, recovery = prepared(1)
    assert selected['end_reason'] == 'duration_limit'
    selected['next_event'] = dict(frame=selected['frames'][-1]+10, type='hit', source='auto')
    result = fit_with_crop_context(track, selected, event, players, source['stride'],
                                   source['calibration'], get_spec('padel'))
    assert result['result']['speed_kmh'] == pytest.approx(40.401, abs=.03)
    assert result['result']['launch_stability']['status'] == 'stable'
    assert result['selection']['frames'] == recovery['selection']['frames']
    assert result['selection']['next_event'] == selected['next_event']


@pytest.mark.parametrize('failure', ['contact_bounded', 'inside_flight'])
def test_next_contact_must_remain_outside_unchanged_duration_window(failure):
    source, selected, event, players, track, context, _ = prepared(1)
    selected['next_event'] = dict(frame=selected['frames'][-1]+10, type='hit', source='auto')
    if failure == 'contact_bounded':
        selected['end_reason'] = context['selection']['end_reason'] = 'contact_guard'
    else:
        selected['next_event']['frame'] = selected['frames'][-2]
    assert revalidate(track, selected, event, players, source['stride'], context) is None
