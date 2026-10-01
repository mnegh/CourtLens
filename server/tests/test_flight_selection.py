"""Automatic intervals must respect temporal, identity and contact boundaries."""
from copy import deepcopy
import numpy as np
import pytest
from courtlens.pipeline.flight_selection import select_flights


def track(fps=25, duration=2):
    n = round(fps*duration)
    return {'fps': fps, 'points_raw': [[float(f), float(f*f/100)] for f in range(n)],
            'accepted': [True]*n, 'segments': [[0, n-1]], 'break_frames': []}


def hit(frame=0):
    return {'frame': frame, 'type': 'hit', 'source': 'auto'}


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_seconds_based_selection_excludes_contacts_and_preserves_inputs(fps):
    t = track(fps); events = [hit(), {'frame': round(.6*fps), 'type': 'floor_bounce', 'source': 'manual'}]
    before = deepcopy((t, events)); result = select_flights(t, events)[0]
    ts = np.array(result['frames'])/fps
    assert result['reason'] is None
    assert ts[0] >= .04-1e-8
    assert ts[-1] < events[1]['frame']/fps-.04-1e-8
    assert result['end_reason'] == 'contact_guard'
    assert result['next_event']['source'] == 'manual'
    assert (t, events) == before


@pytest.mark.parametrize('kind', ['hit', 'floor_bounce', 'wall_bounce', 'net_contact'])
def test_every_contact_hypothesis_ends_support(kind):
    result = select_flights(track(), [hit(), {'frame': 5, 'type': kind, 'source': 'auto'}])[0]
    assert result['frames'] == [1, 2, 3]
    assert result['reason'] == 'insufficient_flight_support'


def test_interpolated_points_cannot_supply_support_or_bridge_long_gap():
    t = track(); t['accepted'][5:10] = [False]*5
    result = select_flights(t, [hit()])[0]
    assert result['frames'] == [1, 2, 3, 4]
    assert result['end_reason'] == 'observation_gap'
    assert result['reason'] == 'insufficient_flight_support'


def test_identity_boundary_cannot_be_crossed_to_get_enough_samples():
    t = track(); t['segments'] = [[0, 4], [5, 49]]
    result = select_flights(t, [hit()])[0]
    assert result['frames'] == [1, 2, 3, 4]
    assert result['end_reason'] == 'identity_end'


def test_can_start_in_an_outgoing_identity_after_short_occlusion():
    t = track(); t['segments'] = [[0, 0], [2, 49]]; t['accepted'][1] = False
    result = select_flights(t, [hit()])[0]
    assert result['reason'] is None
    assert result['frames'][0] == 2


def test_cut_in_occluded_contact_gap_cannot_be_jumped():
    t = track(); t['break_frames'] = [2]; t['accepted'][1] = False
    result = select_flights(t, [hit()])[0]
    assert result['frames'] == []
    assert result['reason'] == 'no_outgoing_identity'


def test_explicit_empty_identity_metadata_stays_empty():
    t = track(); t['segments'] = []
    assert select_flights(t, [hit()])[0]['reason'] == 'no_outgoing_identity'


def test_uses_explicit_irregular_timestamps_with_absolute_origin():
    t = track(60); ts = 100+np.arange(120)*.035
    t['timestamps_s'] = ts.tolist()
    r = select_flights(t, [hit()])[0]
    assert r['contact_time_s'] == 100
    assert r['frames'] == list(range(2, 19))
    assert r['duration_s'] == pytest.approx(.56)


def test_contact_occlusion_does_not_borrow_later_support():
    t = track(); t['accepted'][:5] = [False]*5
    r = select_flights(t, [hit()])[0]
    assert r['reason'] == 'contact_occluded'
    assert r['frames'] == []


def test_conflicting_same_frame_contact_types_abstain():
    r = select_flights(track(), [hit(), {'frame': 0, 'type': 'wall_bounce'}])[0]
    assert r['reason'] == 'conflicting_contact_types'


@pytest.mark.parametrize('frame', [-1, 50, .5, True])
def test_invalid_contact_frame_is_not_silently_rounded(frame):
    with pytest.raises(ValueError, match='contact frame'):
        select_flights(track(), [hit(frame)])


def continuity_case():
    from test_flight import project
    from test_trajectory import cal
    from courtlens.models_ml.flight import simulate_flight
    t = track(); t['width'] = 1920
    p0, v0 = [4., 3., 1.5], [1., 12., 2.]
    ts = (np.arange(50)-5)/25
    xyz = np.array(p0)+ts[:, None]*v0+.5*ts[:, None]**2*np.array([0, 0, -9.81])
    t['points_raw'] = project(xyz, cal()).tolist()
    selection = select_flights(t, [hit(5)])[0]
    result = {'speed_kmh': float(np.linalg.norm(v0)*3.6), 'candidate_kmh': float(np.linalg.norm(v0)*3.6),
              'reason': None, 'p0': p0, 'v0': v0, 'drag_coefficient': 0.}
    return t, selection, result, cal()


def test_launch_continuity_preserves_consistent_flight_and_inputs():
    from courtlens.pipeline.flight_selection import validate_launch_continuity
    t, selection, fit, calibration = continuity_case()
    before = deepcopy((t, selection, fit, calibration))
    r = validate_launch_continuity(t, selection, fit, calibration)
    assert r['reason'] is None
    assert r['launch_continuity']['miss_px'] < 1e-8
    assert (t, selection, fit, calibration) == before


def test_good_outgoing_fit_does_not_excuse_jump_onto_another_object():
    from courtlens.pipeline.flight_selection import validate_launch_continuity
    t, selection, fit, calibration = continuity_case()
    for i in range(6):
        t['points_raw'][i][0] += 150
    r = validate_launch_continuity(t, selection, fit, calibration)
    assert r['speed_kmh'] is None
    assert r['reason'] == 'inconsistent_launch_location'
    assert r['candidate_kmh'] == fit['speed_kmh']


def test_between_frame_impact_has_forward_time_allowance():
    from courtlens.pipeline.flight_selection import validate_launch_continuity
    from courtlens.models_ml.flight import simulate_flight
    from test_flight import project
    t, selection, fit, calibration = continuity_case()
    impact = project(simulate_flight(np.array([.03]), fit['p0'], fit['v0'], drag=0), calibration)[0]
    for i in range(3, 6):
        t['points_raw'][i] = (impact+np.array([0., 3.*(i-5)])).tolist()
    r = validate_launch_continuity(t, selection, fit, calibration)
    assert r['reason'] is None
    assert r['launch_continuity']['checked']
    assert r['launch_continuity']['miss_px'] < 1e-6


@pytest.mark.parametrize('fault', ['occluded', 'new_identity', 'missing_incoming'])
def test_missing_contact_evidence_is_unchecked_not_negative(fault):
    from courtlens.pipeline.flight_selection import validate_launch_continuity
    t, selection, fit, calibration = continuity_case()
    if fault == 'occluded': t['accepted'][5] = False
    if fault == 'new_identity': selection['span'][0] = 6
    if fault == 'missing_incoming': t['accepted'][:5] = [False]*5
    r = validate_launch_continuity(t, selection, fit, calibration)
    assert r['reason'] is None
    assert not r['launch_continuity']['checked']
