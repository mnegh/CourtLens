from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.service_sequence import service_sequences
from courtlens.pipeline.rallies import segment, serve_hits


CASES = json.loads((Path(__file__).parent/'fixtures/amateur_service_sequences.json').read_text())['cases']
APEX_CASES = json.loads((Path(__file__).parent/'fixtures/amateur_service_apex.json').read_text())['cases']


def evaluate(case):
    return service_sequences(case['events'], case['track'],
        {int(k):v for k,v in case['players'].items()}, case['stride'], 10, 6.95)


@pytest.mark.parametrize('case', CASES, ids=lambda c: f"{c['clip_id']}-{c['source_frame']}")
def test_source_reviewed_serves_and_handling_controls(case):
    before = deepcopy(case)
    result = evaluate(case)
    expected = [case['source_frame']-case['source_start_frame']] if case['expected_serve'] else []
    assert [r['frame'] for r in result] == expected
    assert case == before


@pytest.mark.parametrize('missing', ['hit','release','drop','rising_ball','departure',
    'cut','player_identity','wrist','serve_depth'])
def test_incomplete_sequence_does_not_create_a_serve(missing):
    case = deepcopy(next(c for c in CASES if c['source_frame']==23514))
    frame = case['source_frame']-case['source_start_frame']
    evidence = evaluate(case)[0]
    if missing == 'hit': case['events'] = [e for e in case['events'] if e['type']!='hit']
    if missing == 'release':
        for g in range(evidence['descending_frames'][0]): case['track']['accepted'][g] = False
    if missing == 'drop':
        for g in evidence['descending_frames']: case['track']['accepted'][g] = False
    if missing == 'rising_ball':
        for g in evidence['rising_frames']: case['track']['accepted'][g] = False
    if missing == 'departure':
        for g in evidence['observed_launch_frames']: case['track']['accepted'][g] = False
    if missing == 'cut': case['track']['break_frames'] = [frame-5]
    if missing == 'player_identity':
        for g,ps in case['players'].items():
            if int(g)<frame-5:
                for p in ps: p['pid'] = 'different'
    if missing == 'wrist':
        for ps in case['players'].values():
            for p in ps: p['kps'] = []
    if missing == 'serve_depth':
        for ps in case['players'].values():
            for p in ps: p['feet_court'] = [5,10]
    assert evaluate(case) == []


def test_drop_without_a_hand_release_is_not_a_serve():
    case = deepcopy(next(c for c in CASES if c['source_frame']==23514))
    frame = case['source_frame']-case['source_start_frame']
    # Keep the observed ball drop and ensuing hit; remove only early hand evidence.
    for g,ps in case['players'].items():
        if int(g)<frame-5:
            for p in ps: p['kps'] = []
    assert evaluate(case) == []


def test_occluded_drop_remains_a_bracket_without_an_invented_floor_event():
    case = next(c for c in CASES if c['source_frame']==33435)
    evidence = evaluate(case)[0]
    assert evidence['feed_bounce_frame'] is None
    assert evidence['drop_interval'][1]-evidence['drop_interval'][0] == 6
    assert not any(e['type']=='floor_bounce' and e['frame']==evidence['drop_interval'][0]
                   for e in case['events'])


def test_sequence_boundary_splits_a_merged_rally_at_the_service_contact():
    case = next(c for c in CASES if c['source_frame']==23514)
    evidence = evaluate(case)[0]
    frame = evidence['frame']
    events = [dict(frame=frame-25,type='hit',court_y=1),
              dict(frame=evidence['feed_bounce_frame'],type='floor_bounce',court_y=1),
              dict(frame=frame,type='hit',court_y=1),
              dict(frame=frame+10,type='hit',court_y=15)]
    rallies = segment(case['track']['points'],events,25,serve_frames=[frame],
                      feed_frames=[evidence['feed_bounce_frame']])
    assert len(rallies) == 2
    assert rallies[0]['end_frame'] < frame == rallies[1]['start_frame']
    assert frame in serve_hits(rallies,events,10,6.95,[frame])


@pytest.mark.parametrize('case', APEX_CASES, ids=lambda c: f"{c['clip_id']}-{c['source_frame']}")
def test_reviewed_rebound_serves_feeds_and_low_contact_controls(case):
    original = deepcopy(case)
    result = evaluate(case)
    expected = [case['source_frame']-case['source_start_frame']] if case['expected_serve'] else []
    assert [r['frame'] for r in result] == expected
    assert case == original


def test_contact_after_observed_apex_keeps_the_earlier_rising_arc():
    case = next(c for c in APEX_CASES if c['source_frame']==9458)
    result = evaluate(case)[0]
    frame = result['frame']
    xy = case['track']['points_raw']
    assert xy[frame-1][1] > xy[frame-2][1]  # falling before impact
    assert result['rising_frames'][-1] < frame-1
    assert xy[result['rising_frames'][-1]][1] < xy[result['rising_frames'][0]][1]


@pytest.mark.parametrize('mutation', ['cut_after_apex', 'remove_rebound', 'inside_service_line'])
def test_after_apex_contact_still_requires_a_valid_service_sequence(mutation):
    case = deepcopy(next(c for c in APEX_CASES if c['source_frame']==9458))
    result = evaluate(case)[0]
    if mutation == 'cut_after_apex':
        case['track']['break_frames'] = [result['frame']-1]
    elif mutation == 'remove_rebound':
        for g in result['rising_frames']: case['track']['accepted'][g] = False
    else:
        for ps in case['players'].values():
            for p in ps:
                if p.get('pid') == result['player_id']: p['feet_court'][1] = 3.5
    assert evaluate(case) == []


def test_tracking_gap_followed_by_stationary_target_is_not_a_service_launch():
    case = deepcopy(next(c for c in APEX_CASES if c['source_frame']==40832))
    result = evaluate(case)[0]
    assert result['early_launch_gap']
    frame = result['frame']
    fps = case['track']['fps']
    # Keep the genuine drop/contact and missing early flight observations.
    # Replace only the distant post-gap target with a stationary observation.
    target = case['track']['points_raw'][frame+round(.2*fps)]
    for g in range(frame+round(.2*fps), frame+round(.4*fps)+1):
        case['track']['points_raw'][g] = list(target)
        case['track']['points'][g] = list(target)
    assert evaluate(case) == []
