"""Physics experiment: numerical contracts, evidence and review boundaries."""
import json

import cv2
import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.models_ml.flight import fit_flight, simulate_flight
from test_trajectory import cal


def project(points, calibration):
    return cv2.projectPoints(np.ascontiguousarray(points), np.array(calibration['rvec']),
        np.array(calibration['tvec']), np.array(calibration['camera_matrix']), None)[0].reshape(-1, 2)


@pytest.mark.parametrize('fps', [25, 60])
def test_flight_fit_recovers_independent_analytic_projectile(fps):
    t = np.arange(1, round(.5*fps)+1)/fps
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    # Analytic gravity solution, independent of solver's numerical integrator.
    p = p0+t[:, None]*v+.5*t[:, None]**2*np.array([0, 0, -9.81])
    r = fit_flight(t+100, project(p, cal()), cal(), get_spec('padel'), contact_time=100, drag=0)
    assert r['reason'] is None
    assert r['speed_kmh'] == pytest.approx(np.linalg.norm(v)*3.6, rel=1e-5)
    np.testing.assert_allclose(r['p0'], p0, atol=1e-5)
    assert r['comparable_speed_range_kmh'] < .01


def test_integrator_respects_irregular_seconds():
    t = np.array([.0, .027, .071, .18, .413])
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    expected = p0+t[:, None]*v+.5*t[:, None]**2*np.array([0, 0, -9.81])
    np.testing.assert_allclose(simulate_flight(t, p0, v, drag=0), expected, atol=1e-8)


def test_fit_requires_real_temporal_support_and_rejects_bad_calibration():
    t = np.arange(10)/50
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    assert fit_flight(t, project(p, cal()), cal(), get_spec('padel'))['reason'] == 'insufficient_flight_support'
    t = np.arange(10)/25
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    bad = {**cal(), 'pose_reproj_error_px': 20}
    assert fit_flight(t, project(p, cal()), bad, get_spec('padel'))['reason'] == 'poor_calibration'


def test_gru_initial_guess_is_not_a_depth_target():
    t = np.arange(14)/30
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    pixels = project(p, cal())
    before = fit_flight(t, pixels, cal(), get_spec('padel'), drag=0)
    wrong = p+np.array([3, 3, 3])
    after = fit_flight(t, pixels, cal(), get_spec('padel'), drag=0, initial_path=wrong)
    assert after['speed_kmh'] == pytest.approx(before['speed_kmh'], rel=1e-5)
    assert after['initializations'] == before['initializations']+1


def test_invalid_observations_and_contact_time_are_rejected():
    with pytest.raises(ValueError):
        fit_flight([0., .1], [[1, 2], [np.nan, 2]], cal(), get_spec('padel'))
    with pytest.raises(ValueError):
        fit_flight([0., .1], [[1, 2], [2, 3]], cal(), get_spec('padel'), contact_time=.05)


def test_contact_gap_boundary_is_invariant_to_absolute_time_origin():
    t = .12+np.arange(11)/25
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    a = fit_flight(t, project(p, cal()), cal(), get_spec('padel'), drag=0)
    b = fit_flight(t+616.24, project(p, cal()), cal(), get_spec('padel'), contact_time=616.24, drag=0)
    assert a['speed_kmh'] is not None
    assert b['speed_kmh'] == pytest.approx(a['speed_kmh'], rel=1e-6)


@pytest.mark.parametrize('interval_width', [0., .04])
def test_floor_anchor_recovers_analytic_flight_and_keeps_contact_interval(interval_width):
    t = np.arange(1, 15)/30
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    p = p0+t[:, None]*v+.5*t[:, None]**2*np.array([0, 0, -9.81])
    bounce = (v[2]+np.sqrt(v[2]**2+2*9.81*(p0[2]-.033)))/9.81
    bounds = (100+bounce-interval_width/2, 100+bounce+interval_width/2)
    result = fit_flight(t+100, project(p, cal()), cal(), get_spec('padel'),
                        contact_time=100, drag=0, floor_contact=bounds)
    assert result['reason'] is None
    assert result['speed_kmh'] == pytest.approx(np.linalg.norm(v)*3.6, rel=1e-5)
    assert bounds[0]-1e-8 <= result['fitted_floor_time_s'] <= bounds[1]+1e-8
    assert result['fitted_floor_time_s'] == pytest.approx(100+bounce, abs=1e-5)
    assert result['floor_residual_m'] < 1e-5
    assert len(result['points_3d']) == len(t)
    assert len(result['v0']) == 3  # fitted contact time is not a velocity component


@pytest.mark.parametrize('bounds', [(1., .8), (np.nan, 1.), (.2, .6)])
def test_invalid_or_post_contact_observations_cannot_enter_floor_fit(bounds):
    t = np.arange(12)/30
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    with pytest.raises(ValueError):
        fit_flight(t, project(p, cal()), cal(), get_spec('padel'), floor_contact=bounds)


@pytest.mark.parametrize('offset', [0., 12.])
def test_floor_region_is_an_area_not_a_center_measurement(offset):
    t = np.arange(1, 15)/30
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    bounce = (v[2]+np.sqrt(v[2]**2+2*9.81*(p0[2]-.033)))/9.81
    def analytic(times):
        return p0+times[:, None]*v+.5*times[:, None]**2*np.array([0, 0, -9.81])
    uv = project(analytic(np.array([bounce])), cal())[0]
    # Both rectangles contain the true contact; the second has a different center.
    region = np.r_[uv-15+offset, uv+15+offset]
    result = fit_flight(t, project(analytic(t), cal()), cal(), get_spec('padel'),
                       drag=0, floor_contact=(bounce-.02, bounce+.02), floor_region=region)
    assert result['reason'] is None
    assert result['speed_kmh'] == pytest.approx(np.linalg.norm(v)*3.6, rel=1e-5)
    assert result['floor_region_miss_px'] == 0
    np.testing.assert_allclose(result['fitted_floor_pixel'], uv, atol=1e-4)


@pytest.mark.parametrize('region,anchor', [
    ([100, 100, 120, 120], None), ([120, 100, 100, 120], (.8, .9)),
    ([100, 100, np.nan, 120], (.8, .9)), ([-1, 100, 120, 120], (.8, .9)),
    ([100, 100, 120], (.8, .9)),
])
def test_floor_region_requires_valid_bounds_and_contact_time(region, anchor):
    t = np.arange(12)/30
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    with pytest.raises(ValueError, match='floor region'):
        fit_flight(t, project(p, cal()), cal(), get_spec('padel'),
                   floor_contact=anchor, floor_region=region)


def test_incompatible_floor_region_does_not_produce_a_trusted_speed():
    t = np.arange(1, 15)/30
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    result = fit_flight(t, project(p, cal()), cal(), get_spec('padel'), drag=0,
                       floor_contact=(.78, .81), floor_region=[1, 1, 5, 5])
    assert result['speed_kmh'] is None
    assert result['reason'] is not None


@pytest.mark.parametrize('bounds', [(.4, 1.7), (1.4, 3.)])
def test_launch_height_is_an_interval_not_a_target(bounds):
    t = np.arange(1, 15)/30
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    p = p0+t[:, None]*v+.5*t[:, None]**2*np.array([0, 0, -9.81])
    r = fit_flight(t+100, project(p, cal()), cal(), get_spec('padel'),
                   contact_time=100, drag=0, launch_height=bounds)
    assert r['reason'] is None
    assert r['speed_kmh'] == pytest.approx(np.linalg.norm(v)*3.6, rel=1e-5)
    assert r['p0'][2] == pytest.approx(1.5, abs=1e-5)
    assert r['launch_height_miss_m'] == 0
    assert r['launch_height_interval_m'] == list(bounds)
    assert not r['real_speed_validated']


@pytest.mark.parametrize('bounds', [(.3, .2), (.3, .3), (.0, 1.), (.3, 9.),
                                    (.3, np.nan), (.3,), (.3, 1., 2.)])
def test_launch_height_rejects_invalid_context(bounds):
    t = np.arange(12)/30
    p = simulate_flight(t, [4, 3, 1.5], [1, 12, 2], drag=0)
    with pytest.raises(ValueError, match='launch height'):
        fit_flight(t, project(p, cal()), cal(), get_spec('padel'), launch_height=bounds)


def test_conflicting_launch_height_and_floor_does_not_override_image_evidence():
    t = np.arange(1, 15)/30
    p0, v = np.array([4., 3., 1.5]), np.array([1., 12., 2.])
    p = p0+t[:, None]*v+.5*t[:, None]**2*np.array([0, 0, -9.81])
    bounce = (v[2]+np.sqrt(v[2]**2+2*9.81*(p0[2]-.033)))/9.81
    result = fit_flight(t, project(p, cal()), cal(), get_spec('padel'), drag=0,
                       floor_contact=(bounce, bounce), launch_height=(.04, .15))
    assert result['speed_kmh'] is None
    assert result['reason'] is not None
