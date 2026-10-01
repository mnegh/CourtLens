"""Genuine launch overlaps and clean/loose-ball controls from source review."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline import departure_observations as departure
from courtlens.pipeline.flight_selection import select_flights


def case(index=0):
    data = json.loads((Path(__file__).parent/'fixtures/amateur_departure_observations.json').read_text())
    row = data['cases'][index]
    selected = next(s for s in select_flights(row['track'], row['events'])
                    if s['hit_frame'] == row['hit_frame'])
    event = next(e for e in row['events'] if e['type'] == 'hit' and e['frame'] == row['hit_frame'])
    return row, selected, event, {int(f): ps for f, ps in row['players'].items()}


@pytest.mark.parametrize('index', range(6))
def test_source_reviewed_launches_and_controls_are_not_mutated(index):
    row, selected, event, players = case(index)
    original = deepcopy((row, selected, event, players))
    proposal = departure.propose_departure_observations(row['track'], selected, event,
                                                       players, row['stride'])
    assert (proposal['omitted_frames'] if proposal else []) == row['expected_omitted']
    if proposal:
        assert proposal['frames'][-1] == selected['frames'][-1]
        assert proposal['omitted_frames']+proposal['frames'] == selected['frames']
    assert (row, selected, event, players) == original


@pytest.mark.parametrize('failure', [
    'camera_cut', 'identity_break', 'missing_identity', 'missing_identity_metadata', 'unobserved_contact',
    'unobserved_prefix', 'unobserved_tail', 'nonfinite_pixel', 'missing_player',
    'low_pose_confidence', 'nonfinite_pose_confidence', 'missing_wrists',
    'invalid_height', 'competing_player', 'duplicate_identity', 'wrong_event',
    'contact_time_mismatch', 'short_suffix', 'stale_pose', 'rejected_selection'])
def test_missing_or_conflicting_evidence_cannot_discard_observations(failure):
    row, selected, event, players = case(1)
    track = row['track']; hit = row['hit_frame']; first = selected['frames'][0]
    if failure == 'camera_cut':
        track['break_frames'] = [first]
    elif failure == 'identity_break':
        track['identity_break_frames'] = [first+1]
    elif failure == 'missing_identity':
        track['segments'] = []
    elif failure == 'missing_identity_metadata':
        track.pop('segments')
    elif failure.startswith('unobserved_'):
        frame = {'unobserved_contact': hit, 'unobserved_prefix': first,
                 'unobserved_tail': selected['frames'][-1]}[failure]
        track['accepted'][frame] = False
    elif failure == 'nonfinite_pixel':
        track['points_raw'][first] = [float('nan'), 0.]
    elif failure == 'missing_player':
        event['player_id'] = None
    elif failure == 'wrong_event':
        event = {**event, 'frame': hit+1}
    elif failure == 'contact_time_mismatch':
        selected['contact_time_s'] += .04
    elif failure == 'short_suffix':
        selected['frames'] = selected['frames'][:8]
    elif failure == 'stale_pose':
        players = {len(track['accepted'])-1: next(iter(players.values()))}
        row['stride'] = len(track['accepted'])
    elif failure == 'rejected_selection':
        selected['reason'] = 'contact_occluded'
    else:
        for poses in players.values():
            for player in poses[:]:
                if player.get('pid') != event['player_id']:
                    continue
                if failure == 'low_pose_confidence':
                    player['conf'] = .2
                elif failure == 'nonfinite_pose_confidence':
                    player['conf'] = float('nan')
                elif failure == 'missing_wrists':
                    player['kps'] = []
                elif failure == 'invalid_height':
                    player['box'][3] = player['box'][1]
                elif failure in ['duplicate_identity', 'competing_player']:
                    other = deepcopy(player)
                    if failure == 'competing_player':
                        other['pid'] = 'competing_player'
                        for wrist in other['kps'][9:11]:
                            wrist[:2] = track['points_raw'][hit]
                            wrist[2] = 1.
                    poses.append(other)
    assert departure.propose_departure_observations(track, selected, event, players,
                                                    row['stride']) is None


@pytest.mark.parametrize('index', [0, 1, 3])
def test_pixel_scaling_and_timestamp_origin_preserve_selection(index):
    row, selected, event, players = case(index)
    track = row['track']; track['width'] /= 2
    track['points_raw'] = [[v/2 for v in p] if p else None for p in track['points_raw']]
    track['timestamps_s'] = [t+1000 for t in track['timestamps_s']]
    selected['contact_time_s'] += 1000
    for poses in players.values():
        for player in poses:
            player['box'] = [v/2 for v in player['box']]
            player['kps'] = [[x/2, y/2, confidence] for x, y, confidence in player['kps']]
    proposal = departure.propose_departure_observations(track, selected, event, players, row['stride'])
    assert proposal['omitted_frames'] == row['expected_omitted']


@pytest.mark.parametrize('index', [0, 1, 3])
def test_real_fits_cannot_bypass_stability_by_moving_to_launch_limit(index):
    row, selected, event, players = case(index)
    result = departure.fit_with_departure_observations(row['track'], selected, event,
        players, row['stride'], row['calibration'], get_spec('padel'))
    if index == 0:
        assert result['result']['launch_stability']['status'] == 'stable'
        assert result['result']['speed_kmh'] == pytest.approx(66.973, abs=.02)
        assert result['result']['launch_stability']['spread_kmh'] < result['original_result']['launch_stability']['spread_kmh']
    else:
        assert result['original_result']['launch_stability']['status'] == 'unstable'
        assert result['result']['speed_kmh'] is None
        assert result['result']['reason'] == 'departure_stability_unverified'
        assert result['result']['candidate_kmh'] > 0
        assert result['result']['launch_stability']['status'] == 'not_checked'


@pytest.mark.parametrize('status', ['not_checked', 'inconclusive', 'unstable'])
def test_changed_window_requires_explicit_stability(monkeypatch, status):
    row, selected, event, players = case()
    base = dict(speed_kmh=50., reason=None, launch_stability=dict(status='stable'))
    candidate = dict(speed_kmh=None if status == 'unstable' else 55.,
                     candidate_kmh=55., reason='launch_observation_sensitivity' if status == 'unstable' else None,
                     launch_stability=dict(status=status))
    answers = iter([base, candidate])
    monkeypatch.setattr(departure, 'fit_with_launch_stability', lambda *a: next(answers))
    result = departure.fit_with_departure_observations(row['track'], selected, event,
        players, row['stride'], row['calibration'], get_spec('padel'))
    assert result['result']['speed_kmh'] is None
    assert result['result']['launch_stability']['status'] == status
    assert result['original_result'] == base


def test_unchanged_control_uses_original_fit_without_second_call(monkeypatch):
    row, selected, event, players = case(4)
    calls = []
    base = dict(speed_kmh=50., reason=None, launch_stability=dict(status='inconclusive'))
    def fit(*args):
        calls.append(args[1])
        return base
    monkeypatch.setattr(departure, 'fit_with_launch_stability', fit)
    result = departure.fit_with_departure_observations(row['track'], selected, event,
        players, row['stride'], row['calibration'], get_spec('padel'))
    assert calls == [selected]
    assert result == dict(selection=selected, result=base, departure_observations=None)
