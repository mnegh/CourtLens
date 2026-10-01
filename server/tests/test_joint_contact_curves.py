"""Occluded-contact timing, competing intersections and source limitations."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.joint_contact_curves import fit_joint_image_contact


def source():
    return json.loads((Path(__file__).parent/'fixtures/amateur_joint_contact_curves.json').read_text())


def synthetic():
    times = np.arange(31)/25
    dt = times-.6
    incoming = np.array([900, 400])+dt[:, None]*[160, 100]+dt[:, None]**2*[20, 40]
    outgoing = np.array([900, 400])+dt[:, None]*[-160, -240]+dt[:, None]**2*[40, 100]
    points = np.where((times < .6)[:, None], incoming, outgoing).tolist()
    return dict(fps=25, width=1920, height=1080, points_raw=points,
                points=copy.deepcopy(points), accepted=[True]*31, segments=[[0, 30]]), list(range(9, 14)), list(range(17, 24))


def test_known_contact_with_omitted_contact_samples():
    t, before, after = synthetic()
    for f in range(14, 17):
        t['points_raw'][f] = None; t['accepted'][f] = False
    saved = copy.deepcopy(t)
    fit = fit_joint_image_contact(t, before, after)
    assert fit['time_s'] == pytest.approx(.6, abs=1e-8)
    np.testing.assert_allclose(fit['inferred_image_xy'], [900, 400], atol=1e-7)
    assert len(fit['variants']) == 6
    assert fit['metric_speed_kmh'] is None and fit['event_type'] is None
    assert t == saved


@pytest.mark.parametrize('index', [0, 1])
def test_source_crop_timing_is_not_a_ball_identity_or_event_decision(index):
    c = source(); h = c['hypotheses'][index]; before, after = h['before'], h['after']
    fit = fit_joint_image_contact(c['crop'], before, after)
    assert 23931 < c['source_offset']+fit['time_s']*25 < 23932
    assert fit['time_spread_s'] < .02
    assert fit['event_type'] is None and fit['metric_speed_kmh'] is None
    assert fit_joint_image_contact(c['original'], before, after) is None
    mixed = copy.deepcopy(c['original'])
    for f in before+after:
        if np.linalg.norm(np.array(mixed['points_raw'][f])-c['crop']['points_raw'][f]) > 5:
            mixed['points_raw'][f] = c['crop']['points_raw'][f]
    assert fit_joint_image_contact(mixed, before, after) is None


def test_removing_closest_departure_is_checked_too():
    c = source(); h = c['hypotheses'][1]
    result = fit_joint_image_contact(c['crop'], h['before'], h['after'])
    assert any(v['outgoing']['frames'][0] == 16 for v in result['variants'])
    # Retaining a smooth later tail alone is insufficient for stable timing.
    assert fit_joint_image_contact(c['crop'], h['before'], h['after'][1:]) is None


@pytest.mark.parametrize('fault', [
    'few_before', 'few_after', 'unsorted', 'duplicate', 'overlap', 'negative',
    'outside', 'missing_observation', 'missing_raw', 'missing_mask', 'nan_point',
    'outlier', 'camera_cut', 'identity_cut', 'empty_identity', 'protected_gap',
    'protected_anchor', 'long_gap', 'short_duration', 'invalid_width',
])
def test_unsupported_evidence_abstains(fault):
    t, before, after = synthetic(); protected = ()
    if fault == 'few_before': before.pop(0)
    elif fault == 'few_after': after = after[:4]
    elif fault == 'unsorted': before.reverse()
    elif fault == 'duplicate': before[1] = before[0]
    elif fault == 'overlap': after[0] = before[-1]
    elif fault == 'negative': before[0] = -1
    elif fault == 'outside': after[-1] = 31
    elif fault == 'missing_observation': t['accepted'][before[1]] = False
    elif fault == 'missing_raw': t.pop('points_raw')
    elif fault == 'missing_mask': t.pop('accepted')
    elif fault == 'nan_point': t['points_raw'][before[1]][0] = np.nan
    elif fault == 'outlier': t['points_raw'][after[1]][0] += 20
    elif fault == 'camera_cut': t['break_frames'] = [15]
    elif fault == 'identity_cut': t['identity_break_frames'] = [15]
    elif fault == 'empty_identity': t['segments'] = []
    elif fault == 'protected_gap': protected = (15,)
    elif fault == 'protected_anchor': protected = (before[0],)
    elif fault == 'long_gap': after = list(range(23, 30))
    elif fault == 'short_duration': t['fps'] = 60
    elif fault == 'invalid_width': t['width'] = 0
    assert fit_joint_image_contact(t, before, after, protected) is None


def test_uninterrupted_flight_cannot_become_contact():
    t, before, after = synthetic()
    dt = np.arange(31)/25-.6
    t['points_raw'] = (np.array([900, 400])+dt[:, None]*[160, 100]+dt[:, None]**2*[20, 40]).tolist()
    assert fit_joint_image_contact(t, before, after) is None


def test_two_interior_intersections_remain_ambiguous():
    t, before, after = synthetic()
    ts = np.arange(31)/25
    xy = np.array([900, 400])+(ts-.6)[:, None]*[160, 100]
    xy[after, 1] -= 4000*(ts[after]-.56)*(ts[after]-.64)
    t['points_raw'] = xy.tolist()
    assert fit_joint_image_contact(t, before, after) is None


def test_resolution_clock_origin_and_nominal_fps_do_not_change_physical_timing():
    c = source(); h = c['hypotheses'][1]; t = c['crop']
    expected = fit_joint_image_contact(t, h['before'], h['after'])
    t['timestamps_s'] = (1000+np.arange(len(t['points_raw']))/25).tolist()
    t['fps'] = 60  # Explicit times, rather than nominal FPS, carry the clock.
    t['width'] /= 2; t['height'] /= 2
    t['points_raw'] = [None if xy is None else [v/2 for v in xy] for xy in t['points_raw']]
    actual = fit_joint_image_contact(t, h['before'], h['after'])
    assert actual['time_s']-1000 == pytest.approx(expected['time_s'], abs=1e-8)
    np.testing.assert_allclose(actual['inferred_image_xy'], np.array(expected['inferred_image_xy'])/2)


def test_nonmonotonic_timestamps_are_malformed_input():
    t, before, after = synthetic()
    t['timestamps_s'] = (np.arange(31)/25).tolist()
    t['timestamps_s'][15] = t['timestamps_s'][14]
    with pytest.raises(ValueError, match='increase strictly'):
        fit_joint_image_contact(t, before, after)
