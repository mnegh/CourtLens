from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.racket_launch import recover_racket_launches


CASES = json.loads((Path(__file__).parent/'fixtures/amateur_racket_launches.json').read_text())['cases']


@pytest.mark.parametrize('case', CASES, ids=lambda c: str(c['source_frame']))
def test_source_reviewed_launches_and_handling_controls(case):
    track = deepcopy(case['track'])
    players = {int(k): v for k, v in case['players'].items()}
    hits, audit = recover_racket_launches([], track, players, case['stride'], 10, 6.95)
    if case['expected_contact']:
        assert [h['frame']+case['source_start_frame'] for h in hits] == [case['source_frame']]
        assert audit[0]['source'] == 'inferred'
    else:
        assert hits == []
    assert track == case['track']


def launch(fps):
    frame = fps
    t = (np.arange(2*fps+1)-frame)/fps
    points = np.column_stack([500+np.where(t < 0, 0, -700*t),
                              500+np.where(t < 0, -100*t, -600*t)]).tolist()
    player = dict(pid='server', conf=.95, box=[480,380,600,650], feet_court=[5,2],
                  kps=[[0,0,0]]*9+[[510,500,1],[530,500,1]])
    track = dict(points_raw=points, points=points, accepted=[True]*len(points),
                 segments=[[0,len(points)-1]], fps=fps, width=1920)
    return frame, track, {g: [deepcopy(player)] for g in range(len(points))}


@pytest.mark.parametrize('fps', [25,30,50,60])
def test_contact_timing_is_stable_across_frame_rates(fps):
    frame, track, players = launch(fps)
    hits, _ = recover_racket_launches([], track, players, 1, 10, 6.95)
    assert [h['frame'] for h in hits] == [frame]


@pytest.mark.parametrize('missing', ['contact_observations','departure_observations',
    'identity','cut','wrist','departure_identity','departure_confidence','calibration'])
def test_missing_independent_evidence_cannot_create_a_contact(missing):
    frame, track, players = launch(25)
    depth = 6.95
    if missing == 'contact_observations': track['accepted'][frame] = False
    if missing == 'departure_observations': track['accepted'][frame+5:] = [False]*len(track['accepted'][frame+5:])
    if missing == 'identity': track['segments'] = [[0,frame],[frame+1,50]]
    if missing == 'cut': track['break_frames'] = [frame+4]
    if missing == 'wrist':
        for ps in players.values(): ps[0]['kps'] = []
    if missing == 'departure_identity':
        for g in range(frame+5,51): players[g][0]['pid'] = 'changed'
    if missing == 'departure_confidence':
        for g in range(frame+5,51): players[g][0]['conf'] = .2
    if missing == 'calibration': depth = None
    assert recover_racket_launches([], track, players, 1, 10, depth)[0] == []


def test_existing_or_reviewed_contact_owns_its_neighborhood():
    frame, track, players = launch(25)
    events = [dict(frame=frame+2,type='wall_bounce',source='manual')]
    before = deepcopy(events)
    assert recover_racket_launches(events,track,players,1,10,6.95)[0] == []
    assert events == before


def test_smooth_ball_arc_near_a_wrist_is_not_a_contact():
    _, track, players = launch(25)
    t = (np.arange(51)-25)/25
    track['points_raw'] = np.column_stack([500-200*t,500-300*t+600*t*t]).tolist()
    assert recover_racket_launches([],track,players,1,10,6.95)[0] == []
