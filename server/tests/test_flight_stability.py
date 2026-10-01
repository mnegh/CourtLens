"""Physical controls and a real ambiguous launch test prefix sensitivity."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.flight_selection import select_flights
from courtlens.pipeline.flight_stability import fit_with_launch_stability
from test_flight import project
from test_trajectory import cal


def analytic(fps):
    times = np.arange(round(.65*fps))/fps
    velocity = np.array([1., 12., 2.])
    xyz = [4., 3., 1.5]+times[:, None]*velocity+.5*times[:, None]**2*[0, 0, -9.81]
    track = dict(fps=fps, width=1920, points_raw=project(xyz, cal()).tolist(),
                 accepted=[True]*len(times), segments=[[0, len(times)-1]])
    selection = select_flights(track, [dict(type='hit', frame=0, source='auto')])[0]
    return track, selection, cal(), float(np.linalg.norm(velocity)*3.6)


@pytest.mark.parametrize('fps', [25, 50])
def test_independent_analytic_flight_remains_stable_without_mutation(fps):
    track, selection, camera, speed = analytic(fps)
    before = deepcopy((track, selection, camera))
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'), drag=0)
    assert result['speed_kmh'] == pytest.approx(speed, rel=1e-4)
    audit = result['launch_stability']
    assert audit['checked'] and audit['status'] == 'stable'
    assert audit['spread_kmh'] < .01
    assert len(audit['alternatives']) == (2 if fps == 25 else 4)
    assert (track, selection, camera) == before


def real_case():
    data = json.loads((Path(__file__).parent/'fixtures/amateur_launch_stability.json').read_text())
    selection = next(s for s in select_flights(data['track'], data['events'])
                     if s['hit_frame'] == 31647-data['source_start_frame'])
    return data['track'], selection, data['calibration']


def test_real_contact_overlap_is_flagged_without_selecting_a_preferred_speed():
    track, selection, camera = real_case()
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'))
    assert result['reason'] == 'launch_observation_sensitivity'
    assert result['speed_kmh'] is None
    assert result['candidate_kmh'] == pytest.approx(47.904, abs=.02)
    audit = result['launch_stability']
    assert audit['status'] == 'unstable'
    assert audit['spread_kmh'] > audit['tolerance_kmh']
    assert len(audit['alternatives']) == 2
    assert all(a['frames'][-1] == selection['frames'][-1] for a in audit['alternatives'])


def test_observation_gap_is_not_filled_for_a_suffix_check():
    track, selection, camera, _ = analytic(25)
    track['accepted'][2] = False
    with pytest.raises(ValueError, match='unobserved'):
        fit_with_launch_stability(track, selection, camera, get_spec('padel'))


@pytest.mark.parametrize('field', ['break_frames', 'identity_break_frames'])
def test_new_cut_or_identity_boundary_cannot_be_crossed_by_old_selection(field):
    track, selection, camera, _ = analytic(25)
    track[field] = [5]
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'))
    assert result['reason'] == 'identity_or_cut_boundary'
    assert result['speed_kmh'] is None
    assert not result['launch_stability']['checked']


def test_no_supported_suffix_is_explicitly_unchecked():
    track, selection, camera, speed = analytic(25)
    selection['frames'] = selection['frames'][:8]
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'), drag=0)
    assert result['speed_kmh'] == pytest.approx(speed, rel=1e-4)
    assert not result['launch_stability']['checked']
    assert result['launch_stability']['reason'] == 'insufficient_suffix_support'


def test_bad_camera_cannot_be_rescued_by_dropping_observations():
    track, selection, camera, _ = analytic(25)
    camera['pose_reproj_error_px'] = 99
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'))
    assert result['reason'] == 'poor_calibration'
    assert result['speed_kmh'] is None
    assert result['launch_stability']['reason'] == 'base_fit_rejected'
    assert result['launch_stability']['alternatives'] == []


def test_selection_abstention_is_preserved():
    track, selection, camera, _ = analytic(25)
    selection.update(reason='contact_occluded', frames=[])
    result = fit_with_launch_stability(track, selection, camera, get_spec('padel'))
    assert result['reason'] == 'contact_occluded'
    assert result['speed_kmh'] is None
    assert result['launch_stability']['reason'] == 'base_selection_rejected'


@pytest.mark.parametrize('index', [0, 1, 2])
def test_source_reviewed_controls_and_contact_typing_limit(index):
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_launch_stability_controls.json').read_text())
    case = fixture['cases'][index]
    selection = next(s for s in select_flights(case['track'], case['events'])
                     if s['hit_frame'] == case['hit_frame'])
    result = fit_with_launch_stability(case['track'], selection, case['calibration'], get_spec('padel'))
    assert result['launch_stability']['status'] == case['expected_status']
    # Includes a stable floor-bounce false hit: do not equate numerical
    # stability with source-verified event type or physical speed accuracy.
    assert (result['speed_kmh'] is None) == (case['expected_status'] == 'unstable')
