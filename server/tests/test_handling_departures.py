import copy

import pytest

from courtlens.pipeline.events import drop_handling_touches
from courtlens.pipeline.handling_departures import observed_opponent_departure


def case():
    def player(pid, wrist, feet):
        kps = [[0, 0, 0] for _ in range(17)]
        kps[9] = [*wrist, .9]
        kps[10] = [*wrist, .9]
        return dict(pid=pid, conf=.9, box=[wrist[0]-50, 250, wrist[0]+50, 350],
                    feet_court=feet, kps=kps)
    points = [[200+min(140, 10*max(0, f-30)), 300] for f in range(61)]
    track = dict(points_raw=points, accepted=[True]*61, segments=[[0, 60]],
                 fps=25., width=1920)
    players = [player('a', [200, 300], [3, 4]), player('b', [340, 300], [3, 16])]
    poses = {f: copy.deepcopy(players) for f in range(0, 61, 3)}
    event = dict(frame=30, type='hit', player_id='a')
    return event, track, poses


def test_short_image_flight_to_opponent_preserves_existing_final_hit():
    event, track, poses = case()
    original = copy.deepcopy(track)
    evidence = observed_opponent_departure(event, 50, track, poses, 3, 10)
    assert evidence is not None and evidence['receiver_id'] == 'b'
    events = [dict(event, frame=f) for f in [10, 20, 30]] + [dict(event, frame=50, player_id='b')]
    assert drop_handling_touches(events, track['points_raw'], 1920, 25,
                                 track['accepted'])[0] == [events[-1]]
    audit = []
    kept, count = drop_handling_touches(events, track['points_raw'], 1920, 25,
        track['accepted'], departure_evidence=lambda ev, nxt:
            observed_opponent_departure(ev, nxt, track, poses, 3, 10), departure_audit=audit)
    assert kept == events[-2:] and count == 2
    assert audit[0]['chain_frames'] == [10, 20, 30]
    assert audit[0]['outgoing_travel_px'] < audit[0]['handling_travel_threshold_px']
    assert track == original


@pytest.mark.parametrize('failure', ['filled', 'gap', 'identity', 'cut', 'next_hit'])
def test_flight_evidence_stops_at_missing_observations_or_boundaries(failure):
    event, track, poses = case()
    nxt = 50
    if failure == 'filled': track['accepted'][36] = False
    if failure == 'gap': track['points_raw'][36] = None
    if failure == 'identity': track['segments'] = [[0, 37], [38, 60]]
    if failure == 'cut': track['break_frames'] = [38]
    if failure == 'next_hit': nxt = 37
    assert observed_opponent_departure(event, nxt, track, poses, 3, 10) is None


@pytest.mark.parametrize('failure', ['same_side', 'hidden_wrist', 'low_confidence', 'ambiguous', 'one_pose'])
def test_receiver_must_have_unambiguous_opposite_side_pose_support(failure):
    event, track, poses = case()
    if failure == 'one_pose': poses = {42: poses[42], 30: poses[30]}
    for players in poses.values():
        receiver = players[1]
        if failure == 'same_side': receiver['feet_court'][1] = 4
        if failure == 'hidden_wrist': receiver['kps'][9][2] = receiver['kps'][10][2] = .1
        if failure == 'low_confidence': receiver['conf'] = .2
        if failure == 'ambiguous': players.append(dict(copy.deepcopy(receiver), pid='c'))
    assert observed_opponent_departure(event, 45, track, poses, 3, 10) is None


def test_player_walking_away_from_stationary_ball_is_not_outgoing_flight():
    event, track, poses = case()
    track['points_raw'] = [[200, 300] for _ in range(61)]
    for f, players in poses.items():
        for wrist in players[0]['kps'][9:11]: wrist[0] -= max(0, f-30)*20
        for wrist in players[1]['kps'][9:11]: wrist[0] = 200
    assert observed_opponent_departure(event, 50, track, poses, 3, 10) is None


def test_observed_jump_after_launch_cannot_supply_receiver_evidence():
    event, track, poses = case()
    track['points_raw'][38] = [600, 300]
    assert observed_opponent_departure(event, 50, track, poses, 3, 10) is None


def test_preserving_final_hit_does_not_resurrect_earlier_handling_bounces():
    event, track, poses = case()
    events = [dict(event, frame=10), dict(frame=15, type='wall_bounce'),
              dict(event, frame=20), dict(frame=25, type='floor_bounce'),
              event, dict(event, frame=50, player_id='b')]
    kept, count = drop_handling_touches(events, track['points_raw'], 1920, 25,
        track['accepted'], departure_evidence=lambda ev, nxt:
            observed_opponent_departure(ev, nxt, track, poses, 3, 10))
    assert kept == events[-2:] and count == 4
