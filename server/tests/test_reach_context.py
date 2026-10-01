"""Missing players or hidden balls cannot establish an unreachable contact."""
from copy import deepcopy

import pytest

from courtlens.pipeline.contact_context import filter_unreachable_hits


def scene(fps=25, width=1920):
    n = 3*fps
    scale = width/1920
    players = []
    for i in range(4):
        x = (200+200*i)*scale
        kps = [[0, 0, 0] for _ in range(17)]
        kps[9] = [x, 400*scale, .95]
        kps[10] = [x+20*scale, 400*scale, .95]
        players.append(dict(pid=f'p{i}', box=[x-50*scale, 200*scale,
                                              x+50*scale, 600*scale], kps=kps))
    points = [[(1600+g)*scale, 400*scale] for g in range(n)]
    track = dict(points_raw=points, points=points, accepted=[True]*n,
                 segments=[[0, n-1]], break_frames=[], fps=fps, width=width)
    return [dict(frame=fps, type='hit', source='auto')], track, {
        g: deepcopy(players) for g in range(n)}


@pytest.mark.parametrize('fps,width', [(25, 1920), (30, 960), (50, 1920), (60, 1280)])
def test_observed_ball_outside_four_players_reach(fps, width):
    events, track, poses = scene(fps, width)
    original = deepcopy((events, track, poses))
    kept, audit = filter_unreachable_hits(events, track, poses)
    assert kept == [] and len(audit) == 1
    assert audit[0]['frame'] == fps
    assert set(audit[0]['player_ids']) == {'p0', 'p1', 'p2', 'p3'}
    assert min(audit[0]['nearest_wrist_body_heights']) > .9
    assert (events, track, poses) == original


@pytest.mark.parametrize('change', [
    'manual', 'protected', 'floor', 'missing_mask', 'hidden_contact', 'missing_contact',
    'missing_player', 'duplicate_player', 'weak_wrist', 'no_pose', 'single_pose',
    'short_support', 'identity_boundary', 'cut', 'player_identity_change', 'within_reach',
    'closer_partial_reach', 'closer_partial_unknown_wrist',
])
def test_incomplete_or_contradictory_evidence_preserves_event(change):
    events, t, p = scene()
    f = events[0]['frame']
    protected = ()
    if change == 'manual': events[0]['source'] = 'manual'
    if change == 'protected': protected = (f,)
    if change == 'floor': events[0]['type'] = 'floor_bounce'
    if change == 'missing_mask': t['accepted'] = None
    if change == 'hidden_contact': t['accepted'][f] = False
    if change == 'missing_contact': t['points_raw'][f] = None
    if change == 'missing_player': p = {g: ps[:3] for g, ps in p.items()}
    if change == 'duplicate_player':
        for ps in p.values(): ps[3]['pid'] = ps[0]['pid']
    if change == 'weak_wrist':
        for ps in p.values(): ps[3]['kps'][10][2] = .6
    if change == 'no_pose': p = {}
    if change == 'single_pose': p = {f: p[f]}
    if change == 'short_support':
        t['accepted'] = [g in (f-1, f, f+1) for g in range(len(t['points']))]
    if change == 'identity_boundary': t['segments'] = [[0, f], [f+1, len(t['points'])-1]]
    if change == 'cut': t['break_frames'] = [f+1]
    if change == 'player_identity_change':
        for g, ps in p.items():
            if g > f: ps[3]['pid'] = 'new_player'
    if change == 'within_reach': t['points_raw'][f] = [800, 400]
    if change.startswith('closer_partial'):
        partial = deepcopy(p[f][:1])
        partial[0]['box'] = [1500, 200, 1700, 600]
        for k in partial[0]['kps'][9:11]:
            k[:] = [1625, 400, .95 if change == 'closer_partial_reach' else .1]
        p[f] = partial
    assert filter_unreachable_hits(events, t, p, protected) == (events, [])
