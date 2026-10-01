"""Real live/dead gaps, observation loss and protected rally boundaries."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.observed_rally_activity import observed_gap_bridges


CASES = json.loads((Path(__file__).parent / 'fixtures/amateur_observed_rallies.json').read_text())


def evaluate(c, **kwargs):
    return observed_gap_bridges(c['track'], c['events'],
                                suppressed_events=c['suppressed_events'], **kwargs)


@pytest.mark.parametrize('index', range(6))
def test_source_reviewed_live_gaps_and_handling_controls(index):
    c = deepcopy(CASES[index]); original = deepcopy(c)
    rows = evaluate(c)
    assert [(r['before'], r['after']) for r in rows] == (
        [(c['before'], c['after'])] if c['expected_bridge'] else [])
    assert c == original
    for row in rows:
        assert all(c['track']['accepted'][f] for f in row['supported_frames'])
        assert row['largest_remaining_gap_s'] <= 2


@pytest.mark.parametrize('fault', ['no_raw', 'no_spans', 'empty_spans', 'no_context',
    'camera_cut', 'identity_cut', 'serve', 'feed', 'terminal', 'suppressed_hit',
    'stationary', 'jumps', 'interpolated_left', 'interpolated_right',
    'long_clock', 'short_clock', 'nan_points', 'invalid_width'])
def test_missing_motion_or_ambiguous_boundaries_prevent_join(fault):
    c = deepcopy(CASES[0]); t = c['track']; a, b = c['before'], c['after']; kw = {}
    if fault == 'no_raw': t.pop('points_raw')
    if fault == 'no_spans': t.pop('segments')
    if fault == 'empty_spans': t['segments'] = []
    if fault == 'no_context': c['suppressed_events'] = None
    if fault == 'camera_cut': t['break_frames'] = [a + 1]
    if fault == 'identity_cut': t['identity_break_frames'] = [b]
    if fault in ['serve', 'feed', 'terminal']: kw['boundary_frames'] = [a + 1]
    if fault == 'suppressed_hit': c['suppressed_events'] = [dict(frame=a + 1, type='hit')]
    if fault == 'stationary': t['points_raw'] = [[100., 100.]] * len(t['points_raw'])
    if fault == 'jumps': t['points_raw'] = [[100. if f % 2 else 1800., 100.] for f in range(len(t['points_raw']))]
    if fault == 'interpolated_left': t['accepted'][:(a+b)//2] = [False] * ((a+b)//2)
    if fault == 'interpolated_right': t['accepted'][(a+b)//2:] = [False] * (len(t['accepted'])-(a+b)//2)
    if fault == 'long_clock': t['timestamps_s'] = [v * 5 for v in t['timestamps_s']]
    if fault == 'short_clock': t['timestamps_s'] = [v / 5 for v in t['timestamps_s']]
    if fault == 'nan_points': t['points_raw'] = [[float('nan'), 100.]] * len(t['points_raw'])
    if fault == 'invalid_width': t['width'] = float('nan')
    assert evaluate(c, **kw) == []


def test_display_interpolation_cannot_change_motion_evidence():
    c = deepcopy(CASES[0]); before = evaluate(c)
    c['track']['points'] = [[999., 999.]] * len(c['track']['points'])
    assert evaluate(c) == before


def test_camera_resolution_and_clock_origin_do_not_change_selected_pair():
    c = deepcopy(CASES[0]); t = c['track']; t['width'] /= 2
    t['points_raw'] = [[v / 2 for v in p] if p else None for p in t['points_raw']]
    t['timestamps_s'] = [v + 300 for v in t['timestamps_s']]
    assert [(r['before'], r['after']) for r in evaluate(c)] == [(c['before'], c['after'])]


def test_disproved_wall_is_not_treated_as_a_suppressed_racket_contact():
    c = deepcopy(CASES[0]); c['suppressed_events'] = [dict(frame=c['before']+1, type='wall_bounce')]
    assert evaluate(c)


def test_real_later_motion_cannot_resurrect_a_hitless_preparation_group():
    c = deepcopy(CASES[0]); assert evaluate(c)
    for e in c['events']:
        if e['frame'] <= c['before'] and e['type'] == 'hit':
            e['type'] = 'wall_bounce'
    assert evaluate(c) == []


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_motion_support_uses_seconds_at_different_frame_rates(fps):
    n = 5*fps; times = [f/fps for f in range(n)]
    t = dict(fps=fps, width=1920, points_raw=[[100+200*s, 200+20*s*s] for s in times],
             accepted=[True]*n, segments=[[0,n-1]], timestamps_s=times)
    a,b = fps,4*fps
    rows = observed_gap_bridges(t, [dict(frame=a, type='hit'), dict(frame=b, type='hit')], suppressed_events=[])
    assert [(r['before'],r['after']) for r in rows] == [(a,b)]


@pytest.mark.parametrize('enabled,manual', [(False,False), (True,False), (True,True)])
def test_stage_is_opt_in_and_preserves_manual_winner_and_bounds(tmp_path, monkeypatch, enabled, manual):
    from sqlmodel import SQLModel, Session, create_engine, select
    from courtlens.db.models import Event, Rally
    from courtlens.pipeline import rallies
    c = deepcopy(CASES[0]); t = c['track']; a,b = c['before'],c['after']
    engine = create_engine('sqlite:///'+str(tmp_path/'test.sqlite'))
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(rallies, 'session', lambda: Session(engine))
    monkeypatch.setattr(rallies, 'clip_dir', lambda _: tmp_path)
    (tmp_path/'track.json').write_text(json.dumps(t))
    (tmp_path/'event_context.json').write_text(json.dumps({'suppressed_candidates': []}))
    evs = [dict(frame=a,type='hit'),dict(frame=b,type='hit')]
    baseline = rallies.segment(t['points'],evs,t['fps'])
    assert len(baseline) == 2
    with Session(engine) as s:
        for ev in evs: s.add(Event(clip_id='test',**ev))
        for i,r in enumerate(baseline):
            s.add(Rally(clip_id='test',index=i,start_frame=r['start_frame'],end_frame=r['end_frame'],
                        winner='near' if manual else None,winner_source='manual' if manual else 'auto'))
        s.commit()
    rallies.run('test',lambda _:None,experimental_observed_rally_bridges=enabled)
    with Session(engine) as s:
        result = list(s.exec(select(Rally).order_by(Rally.index)))
        assert len(result) == (1 if enabled and not manual else 2)
        if manual:
            assert [(r.start_frame,r.end_frame,r.winner,r.winner_source) for r in result] == [
                (r['start_frame'],r['end_frame'],'near','manual') for r in baseline]
        assert len(list(s.exec(select(Event)))) == 2
    engine.dispose()
