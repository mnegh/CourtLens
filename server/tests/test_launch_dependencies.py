"""Real merge conflicts and airborne releases, plus evidence-withdrawal controls."""
from copy import deepcopy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.racket_wall_conflicts import resolve_racket_wall_conflicts
from courtlens.pipeline.release_apex import filter_release_apexes
from courtlens.pipeline.launch_apex import rally_activity_frames


def cases(kind):
    return json.loads((Path(__file__).parent/'fixtures/amateur_launch_dependencies.json').read_text())[kind]


def apply(c, kind):
    args = (c['track'], {int(f): ps for f, ps in c['players'].items()}, c['stride'])
    if kind == 'conflicts':
        return resolve_racket_wall_conflicts(c['walls'], c['learned'], *args)
    return filter_release_apexes(c['events'], *args)


@pytest.mark.parametrize('kind', ['conflicts', 'releases'])
def test_full_source_fixture(kind):
    for c in cases(kind):
        original = deepcopy(c)
        kept, audit = apply(c, kind)
        assert c == original
        target = next(e for e in c['walls' if kind == 'conflicts' else 'events']
                      if e['frame'] == c['frame'] and e['type'] == 'wall_bounce')
        assert (target not in kept) == c['remove'], (c['clip_id'], c['source_frame'])
        if kind == 'releases':
            assert all(e in c['events'] for e in kept)  # Suppression never creates a hit.
            assert rally_activity_frames(kept, c['track'], audit) == []


@pytest.mark.parametrize('kind', ['conflicts', 'releases'])
@pytest.mark.parametrize('fault', ['manual_wall', 'strong_wall', 'missing_confidence',
    'nan_confidence', 'missing_raw', 'missing_segments', 'empty_segments', 'unobserved',
    'missing_point', 'nan_point', 'camera_cut', 'identity_cut', 'segment_gap',
    'no_pose', 'weak_pose', 'nan_pose', 'missing_wrists', 'nan_wrist', 'competing_player',
    'neighbor_contact', 'same_frame_contact'])
def test_missing_or_conflicting_evidence_retains_wall(kind, fault):
    c = next(c for c in cases(kind) if c['remove'])
    track = c['track']; f = c['frame']
    target = next(e for e in c['walls' if kind == 'conflicts' else 'events']
                  if e['frame'] == f and e['type'] == 'wall_bounce')
    if fault == 'manual_wall': target['source'] = 'manual'
    if fault == 'strong_wall': target['confidence'] = .9
    if fault == 'missing_confidence': target['confidence'] = None
    if fault == 'nan_confidence': target['confidence'] = float('nan')
    if fault == 'missing_raw': track.pop('points_raw')
    if fault == 'missing_segments': track.pop('segments')
    if fault == 'empty_segments': track['segments'] = []
    if fault == 'unobserved': track['accepted'][f] = False
    if fault == 'missing_point': track['points_raw'][f] = None
    if fault == 'nan_point': track['points_raw'][f] = [float('nan'), 1]
    if fault == 'camera_cut': track['break_frames'] = [f]
    if fault == 'identity_cut': track['identity_break_frames'] = [f]
    if fault == 'segment_gap': track['segments'] = [[0,f-1], [f+1,len(track['accepted'])-1]]
    if fault == 'no_pose': c['players'] = {}
    for ps in c['players'].values():
        for p in ps:
            if fault == 'weak_pose': p['conf'] = .1
            if fault == 'nan_pose': p['box'][3] = float('nan')
            if fault == 'missing_wrists': p['kps'] = []
            if fault == 'nan_wrist':
                for k in p['kps'][9:11]: k[0] = float('nan')
        if fault == 'competing_player':
            ps.extend({**deepcopy(p), 'pid': p['pid']+'_competitor'} for p in list(ps) if p.get('pid'))
    if fault in ('neighbor_contact', 'same_frame_contact'):
        event = dict(frame=f+(fault == 'neighbor_contact'), type='floor_bounce', confidence=.6)
        c['learned' if kind == 'conflicts' else 'events'].append(event)
    kept, audit = apply(c, kind)
    assert target in kept and not any(a['frame'] == f for a in audit)


@pytest.mark.parametrize('kind', ['conflicts', 'releases'])
def test_time_origin_and_image_scale_do_not_change_decision(kind):
    c = next(c for c in cases(kind) if c['remove'])
    expected = apply(c, kind)[0]
    c['track']['timestamps_s'] = [v+9000 for v in c['track']['timestamps_s']]
    for name in ['points', 'points_raw']:
        c['track'][name] = [None if p is None else [v*.5 for v in p] for p in c['track'][name]]
    c['track']['width'] *= .5; c['track']['height'] *= .5
    for ps in c['players'].values():
        for p in ps:
            p['box'] = [v*.5 for v in p['box']]
            p['kps'] = [[x*.5,y*.5,v] for x,y,v in p['kps']]
    assert apply(c, kind)[0] == expected


@pytest.mark.parametrize('kind', ['conflicts', 'releases'])
def test_real_elapsed_time_limits_support(kind):
    c = next(c for c in cases(kind) if c['remove'])
    c['track']['timestamps_s'] = [10*t for t in c['track']['timestamps_s']]
    assert not apply(c, kind)[1]


@pytest.mark.parametrize('kind', ['conflicts', 'releases'])
def test_invalid_time_raises(kind):
    c = next(c for c in cases(kind) if c['remove'])
    c['track']['timestamps_s'][1] = c['track']['timestamps_s'][0]
    with pytest.raises(ValueError, match='increase strictly'): apply(c, kind)


@pytest.mark.parametrize('fault', ['weak_hit', 'manual_hit', 'no_hit', 'second_hit', 'no_turn'])
def test_arbitration_requires_existing_supported_hit(fault):
    c = next(c for c in cases('conflicts') if c['remove'])
    hit = next(e for e in c['learned'] if abs(e['frame']-c['frame'])<=3)
    if fault == 'weak_hit': hit['confidence'] = .59
    if fault == 'manual_hit': hit['source'] = 'manual'
    if fault == 'no_hit': c['learned'].remove(hit)
    if fault == 'second_hit': c['learned'].append({**hit, 'frame':hit['frame']+1})
    if fault == 'no_turn':
        h = hit['frame']; xy = c['track']['points_raw']; v = np.array(xy[h])-xy[h-1]
        for g in range(h+1, len(xy)): xy[g] = (np.array(xy[h])+v*(g-h)).tolist()
    assert not apply(c, 'conflicts')[1]


def test_default_processing_is_unchanged():
    from courtlens.pipeline.events import run
    for flag in ['experimental_racket_wall_conflicts','experimental_release_apexes']:
        assert inspect.signature(run).parameters[flag].default is False


@pytest.mark.parametrize('case', [c for c in cases('releases') if not c['remove']],
                         ids=lambda c: f"{c['clip_id']}_{c['source_frame']}")
def test_real_walls_survive_without_preceding_hit_labels(case):
    # The fallback exists specifically when launch classification is missing.
    case['events'] = [e for e in case['events'] if e['type'] != 'hit']
    kept, audit = apply(case, 'releases')
    assert kept == case['events'] and not audit
