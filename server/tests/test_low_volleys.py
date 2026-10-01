import copy
import inspect
import json
from pathlib import Path

import pytest

from courtlens.pipeline.events import run
from courtlens.pipeline.low_volleys import retype_low_volleys


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_low_volley_controls.json').read_text())['cases']


def positive():
    case = next(c for c in cases() if c['source_frame'] == 31647)
    return case['events'], case['track'], {int(k): v for k, v in case['players'].items()}, case['frame']


@pytest.mark.parametrize('case', cases(), ids=lambda c: f"{c['clip_id']}_{c['source_frame']}")
def test_source_reviewed_volley_floor_handling_and_tracking_controls(case):
    events, track = case['events'], case['track']
    players = {int(k): v for k, v in case['players'].items()}
    old_events, old_track, old_players = copy.deepcopy((events, track, players))
    changes = retype_low_volleys(events, track, players)
    assert track == old_track and players == old_players
    assert [e['frame'] for e in events] == [e['frame'] for e in old_events]
    if case['source_frame'] == 31647:
        assert len(changes) == 1 and changes[0]['frame'] == case['frame']
        event = next(e for e in events if e['frame'] == case['frame'])
        assert event['type'] == 'hit' and event['player_id'] == 'near_a'
        assert changes[0]['previous_hit_frame']+case['source_start_frame'] == 31626
        assert all(e == old for e, old in zip(events, old_events) if e is not event)
    else:
        # Includes a real floor behind a foreground player, two handling taps,
        # a shoe switch, an occluded interaction, and an early racket centroid.
        assert changes == [] and events == old_events


@pytest.mark.parametrize('failure', [
    'missing_incoming', 'filled_contact', 'missing_outgoing', 'cut', 'identity',
    'next_contact', 'manual', 'weak_knees', 'same_side', 'unattributed_source',
    'ambiguous_receiver', 'outgoing_jump', 'no_departure',
])
def test_missing_or_conflicting_exchange_evidence_cannot_retype(failure):
    events, track, players, f = positive()
    event = next(e for e in events if e['frame'] == f)
    previous = max((e for e in events if e['type'] == 'hit' and e['frame'] < f), key=lambda e: e['frame'])
    if failure == 'missing_incoming': track['points_raw'][f-10] = None
    if failure == 'filled_contact': track['accepted'][f] = False
    if failure == 'missing_outgoing': track['accepted'][f+5] = False
    if failure == 'cut': track['break_frames'] = [f-10]
    if failure == 'identity': track['identity_break_frames'] = [f-10]
    if failure == 'next_contact': events.append(dict(frame=f+6, type='wall_bounce'))
    if failure == 'manual': event['source'] = 'manual'
    if failure == 'unattributed_source': previous.pop('player_id')
    for ps in players.values():
        if failure == 'same_side':
            for p in ps: p['feet_court'][1] = 5.
        if failure == 'weak_knees':
            for p in ps: p['kps'][13][2] = .1
        if failure == 'ambiguous_receiver':
            receiver = next(p for p in ps if p['pid'] == 'near_a')
            ps.append(dict(copy.deepcopy(receiver), pid='ambiguous'))
    if failure == 'outgoing_jump': track['points_raw'][f+6] = [1700., 100.]
    if failure == 'no_departure':
        for g in range(f+1, f+10): track['points_raw'][g] = list(track['points_raw'][f])
    old = copy.deepcopy(events)
    assert retype_low_volleys(events, track, players) == []
    assert events == old


def test_experiment_is_disabled_by_default():
    assert inspect.signature(run).parameters['experimental_low_volleys'].default is False
