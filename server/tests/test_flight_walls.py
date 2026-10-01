"""Physical wall checks must not confuse above-wall exits with collisions."""
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.models_ml.flight import fit_flight
from courtlens.models_ml.flight_walls import check_back_walls
from test_flight import project
from test_trajectory import cal


@pytest.mark.parametrize('points,reason', [
    ([[5, 18, 1], [5, 19, 1]], None),
    ([[5, 19, 1], [5, 21, 1]], 'flight_crosses_back_wall'),
    ([[5, 21, 1], [5, 19, 1]], 'flight_crosses_back_wall'),
    ([[5, 1, 1], [5, -1, 1]], 'flight_crosses_back_wall'),
    ([[5, -1, 1], [5, 1, 1]], 'flight_crosses_back_wall'),
    ([[5, 20.2, 1], [5, 21, 2]], 'unsupported_launch_behind_back_wall'),
    ([[5, -.2, 1], [5, -1, 2]], 'unsupported_launch_behind_back_wall'),
    ([[5, 19, 5], [5, 21, 5], [5, 22, 2]], None),
    ([[5, 21, 5], [5, 19, 5], [5, 18, 2]], None),
    ([[11, 19, 1], [11, 21, 1]], None),  # beyond the finite back wall
    ([[5, 20, 1], [5, 19, 1]], None),  # departure from a wall contact
    ([[5, 19, 1], [5, 20, 1]], None),  # arrival at terminal contact
    ([[5, 19.99, 1], [5, 20.01, 1]], None),
    ([[5, 20.01, 1], [5, 20.02, 1]], None),
    ([[9, 10, 1], [11, 10, 1]], None),  # side doors are not modeled
])
def test_finite_back_wall_geometry(points, reason):
    result = check_back_walls(np.arange(len(points))*.1, points, get_spec('padel'))
    assert result['checked'] and result['reason'] == reason
    if reason == 'flight_crosses_back_wall':
        crossings = [c for w in result['walls'] for c in w['solid_crossings']]
        assert len(crossings) == 1
        assert crossings[0]['time_after_launch_s'] == pytest.approx(.05)
        assert crossings[0]['xyz'][1] in (0., 20.)


def test_tennis_has_no_enclosure():
    result = check_back_walls([0, .1], [[5, 23, 1], [5, 25, 1]], get_spec('tennis'))
    assert not result['checked'] and result['reason'] is None


@pytest.mark.parametrize('times,points', [
    ([0, 0], [[5, 19, 1], [5, 21, 1]]),
    ([0, .1], [[5, 19, 1], [5, np.nan, 1]]),
    ([0, .1], [[5, 19, 1]]),
])
def test_wall_check_rejects_invalid_paths(times, points):
    with pytest.raises(ValueError):
        check_back_walls(times, points, get_spec('padel'))


@pytest.mark.parametrize('p0,v0,reason', [
    ([4, 19, 1.5], [1, 8, 2], 'flight_crosses_back_wall'),
    ([4, 20.5, 1.5], [1, 2, 2], 'unsupported_launch_behind_back_wall'),
    ([4, 19, 4.5], [1, 8, 2], None),
])
def test_fit_checks_physics_without_changing_solution(p0, v0, reason):
    times = np.arange(1, 11)/25
    points = np.array(p0)+times[:, None]*v0+.5*times[:, None]**2*[0, 0, -9.81]
    fit = fit_flight(times, project(points, cal()), cal(), get_spec('padel'), drag=0)
    assert fit['reason'] == reason
    assert (fit['speed_kmh'] is None) == (reason is not None)
    # A geometry veto must retain the original diagnostic fit, not substitute
    # a plausible-looking depth and speed from a different initialization.
    np.testing.assert_allclose(fit['p0'], p0, atol=1e-4)
    np.testing.assert_allclose(fit['v0'], v0, atol=1e-4)
    assert fit['candidate_kmh'] == pytest.approx(np.linalg.norm(v0)*3.6, rel=1e-5)


def test_source_receiver_fit_is_withheld_despite_low_reprojection_error():
    case = json.loads((Path(__file__).parent/'fixtures/amateur_receiver_flight_wall.json').read_text())
    fit = fit_flight(case['times'], case['pixels'], case['calibration'], get_spec('padel'),
                     contact_time=case['contact_time'])
    assert fit['reason'] == 'unsupported_launch_behind_back_wall'
    assert fit['speed_kmh'] is None
    assert fit['candidate_kmh'] == pytest.approx(35.6714254, abs=.001)
    assert fit['rms_px'] < 2.1
    np.testing.assert_allclose(fit['p0'], case['previous_p0'], atol=1e-5)
    wall = next(w for w in fit['back_wall_check']['walls'] if w['wall_id'] == 'back_far')
    assert wall['unsupported_outside_launch']
    assert wall['launch_signed_distance_m'] < -.12
