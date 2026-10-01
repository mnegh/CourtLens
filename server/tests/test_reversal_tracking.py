"""Outgoing detections must survive a real turn without inventing a flight."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.tracking import _filter_candidates, _reversal_path, build_track


def sequence(fps=25, width=1920):
    scale = width/1920
    rate = fps/25
    hit = round(.8*fps)
    xy = []
    candidates = []
    vertex = np.array([900., 700.])
    for f in range(round(1.6*fps)):
        velocity = np.array([20., 8.]) if f <= hit else np.array([-15., -55.])
        point = (vertex+velocity*(f-hit)/rate)*scale
        xy.append(point)
        candidates.append([[*point, .95]])
        if hit < f <= hit+6:
            ghost = (vertex+np.array([20., 8.])*(f-hit)/rate)*scale
            candidates[-1].append([*ghost, .4])
    return candidates, xy, hit


@pytest.mark.parametrize('fps,width', [(25, 1920), (30, 1280), (50, 1920), (60, 960)])
def test_turn_keeps_real_outgoing_candidates_across_frame_rates(fps, width):
    candidates, truth, hit = sequence(fps, width)
    original = deepcopy(candidates)
    audit = []
    _, spans, accepted, raw = build_track(candidates, width, fps, association_audit=audit)
    for f in range(hit+1, hit+5):
        assert accepted[f]
        np.testing.assert_allclose(raw[f], truth[f])
    assert any(a <= hit < hit+4 <= b for a, b in spans)
    assert candidates == original
    if fps == 25:
        assert audit[0]['frame'] == hit+1
        assert audit[0]['observed_support_frames'] == [hit+1, hit+2, hit+3]


@pytest.mark.parametrize('change', ['weak_future', 'missing_future', 'disconnected',
    'ambiguous_branch', 'missing_anchor', 'faint_anchor', 'smooth_motion'])
def test_unsubstantiated_turn_does_not_override_the_gate(change):
    cs, points, hit = sequence()
    f = hit+1
    if change == 'weak_future': cs[f+1][0][2] = .6
    if change == 'missing_future': cs[f+1] = []
    if change == 'disconnected':
        for row in cs[f:f+3]: row[0][0] += 100
    if change == 'ambiguous_branch':
        for row in cs[f:f+3]: row[1][2] = .8
    if change == 'missing_anchor': points[hit] = None
    if change == 'faint_anchor': cs[hit][0][2] = .4
    if change == 'smooth_motion':
        for g in range(f, f+3): cs[g][0][:2] = points[hit]+np.array([20., 8.])*(g-hit)
    assert _reversal_path(cs, f, points, np.array([20., 8.]), None, 1, 1) is None


def test_camera_cut_cannot_supply_future_turn_evidence():
    cs, _, hit = sequence()
    audit = []
    build_track(cs, 1920, 25, [hit+2], audit)
    assert not any(a['frame'] == hit+1 for a in audit)


def test_audit_uses_global_frames_after_cut():
    cs, _, hit = sequence()
    audit = []
    build_track([[]]*10+cs, 1920, 25, [10], audit)
    assert audit[0]['frame'] == hit+11
    assert audit[0]['anchor_frame'] == hit+10


def test_spare_ball_location_is_available_later_to_moving_ball():
    stationary = [[[500., 400., .9]] for _ in range(20)]
    flight = [[[200.+30*f, 400., .95]] for f in range(20)]
    cs = stationary+[[]]*15+flight
    masked = _filter_candidates(cs, np.ones((1080//8+1, 1920//8+1), dtype=bool))
    _, _, accepted, raw = build_track(masked, 1920, 25)
    assert not any(accepted[:20])
    assert accepted[45]  # the moving ball crosses the former spare-ball location
    np.testing.assert_allclose(raw[45], [500., 400.])


def test_reviewed_volley_recovers_visible_ball_instead_of_racket_blob():
    case = json.loads((Path(__file__).parent/'fixtures/amateur_reversal_candidates.json').read_text())
    audit = []
    _, _, accepted, raw = build_track(case['candidates'], case['width'], case['fps'],
                                     association_audit=audit)
    for ball in case['reviewed_balls']:
        f = ball['frame']-case['first_frame']
        assert accepted[f]
        assert np.linalg.norm(raw[f]-ball['xy']) <= ball['tolerance_px']
    assert any(a['frame']+case['first_frame'] == 26661 for a in audit)
