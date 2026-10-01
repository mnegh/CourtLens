"""Joint floor/racket hypothesis: independent physics and evidence contracts."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.models_ml.bounce_launch import fit_bounce_launch
from test_trajectory import cal


def synthetic(offset=0., sideways_change=.3):
    # Closed-form projectile positions generated independently of fitter state.
    tb, th = .24, .76
    bounce = np.array([4., 15., .033])
    incoming = np.array([.2+sideways_change, -.4, -4.5])
    middle = np.array([.2, -.4, 3.6])
    outgoing = np.array([2., -12., 2.])
    gravity = np.array([0., 0., -9.81])
    hit = bounce+middle*(th-tb)+gravity*(th-tb)**2/2
    branches = []
    for times, point, velocity, start in [
        (np.array([.01,.05,.09,.13,.17,.21]), bounce, incoming, tb),
        (np.array([.25,.29,.33,.37,.41,.45,.49,.53]), bounce, middle, tb),
        (np.array([.79,.83,.87,.91,.95,.99,1.03,1.07]), hit, outgoing, th),
    ]:
        dt = times-start
        xyz = point+dt[:,None]*velocity+dt[:,None]**2*gravity/2
        c = cal()
        uv = cv2.projectPoints(xyz, np.array(c['rvec']), np.array(c['tvec']),
                               np.array(c['camera_matrix']), None)[0].reshape(-1,2)
        branches.append((times+offset, uv))
    return branches, dict(bounce=bounce, hit=hit, tb=tb+offset, th=th+offset,
                          incoming=incoming, middle=middle, outgoing=outgoing)


@pytest.mark.parametrize('tolerance,change', [(None,.3),(.5,.3),(0.,0.)])
def test_recovers_independent_three_branch_projectile(tolerance, change):
    branches, truth = synthetic(sideways_change=change)
    untouched = copy.deepcopy(branches)
    result = fit_bounce_launch(branches, cal(), get_spec('padel'),
                               tangential_tolerance_mps=tolerance)
    assert result['reason'] is None
    assert result['event_type'] is result['metric_speed_kmh'] is None
    fit = result['best']
    assert fit['success'] and fit['rms_px'] < 1e-5
    assert fit['bounce_time_s'] == pytest.approx(truth['tb'],abs=1e-5)
    assert fit['hit_time_s'] == pytest.approx(truth['th'],abs=1e-5)
    for key, expected in [('bounce_xyz','bounce'),('hit_xyz','hit'),
                          ('pre_velocity','incoming'),('middle_velocity','middle'),
                          ('outgoing_velocity','outgoing')]:
        np.testing.assert_allclose(fit[key],truth[expected],atol=1e-4)
    assert fit['diagnostic_speed_kmh'] == pytest.approx(3.6*np.linalg.norm(truth['outgoing']),abs=1e-4)
    if tolerance is not None:
        assert all(f['horizontal_velocity_change_mps'] <= tolerance+1e-12 for f in result['fits'])
    for original, after in zip(untouched,branches):
        for a,b in zip(original,after):np.testing.assert_array_equal(a,b)


def test_absolute_clock_does_not_change_fit():
    branches, truth = synthetic(offset=1500.,sideways_change=0.)
    fit = fit_bounce_launch(branches,cal(),get_spec('padel'),tangential_tolerance_mps=0.)['best']
    assert fit['bounce_time_s'] == pytest.approx(truth['tb'],abs=1e-5)
    assert fit['hit_time_s'] == pytest.approx(truth['th'],abs=1e-5)
    np.testing.assert_allclose(fit['outgoing_velocity'],truth['outgoing'],atol=1e-4)


@pytest.mark.parametrize('branch',[0,1,2])
def test_sparse_observations_cannot_be_filled_by_fitter(branch):
    branches,_ = synthetic()
    branches[branch] = tuple(a[:3] for a in branches[branch])
    result = fit_bounce_launch(branches,cal(),get_spec('padel'))
    assert result['reason'] == 'insufficient_branch_support'
    assert result['metric_speed_kmh'] is result['event_type'] is None


@pytest.mark.parametrize('fault',['nan','unordered','duplicate','pixels_shape','overlap','count'])
def test_invalid_branches_raise(fault):
    b,_ = synthetic()
    if fault=='nan':b[0][1][0,0]=np.nan
    if fault=='unordered':b[0][0][1]=-.1
    if fault=='duplicate':b[0][0][1]=b[0][0][0]
    if fault=='pixels_shape':b[0]=(b[0][0],b[0][1][:,:1])
    if fault=='overlap':b[1]=(b[1][0]-.1,b[1][1])
    if fault=='count':b=b[:2]
    with pytest.raises(ValueError):fit_bounce_launch(b,cal(),get_spec('padel'))


@pytest.mark.parametrize('tolerance',[-1.,np.nan,np.inf])
def test_invalid_horizontal_change_bounds_raise(tolerance):
    b,_=synthetic()
    with pytest.raises(ValueError):fit_bounce_launch(b,cal(),get_spec('padel'),tangential_tolerance_mps=tolerance)


@pytest.mark.parametrize('fault,reason',[('gap','discontinuous_branch'),('floor_gap','contact_gap_unsupported'),('hit_gap','contact_gap_unsupported'),('calibration','poor_calibration')])
def test_unsupported_geometry_abstains(fault,reason):
    b,_=synthetic();c=cal()
    if fault=='gap':b[0][0][0]-=.2
    if fault=='floor_gap':b[0]=(b[0][0]-.1,b[0][1])
    if fault=='hit_gap':b[2]=(b[2][0]+.6,b[2][1])
    if fault=='calibration':c['pose_reproj_error_px']=20.
    result=fit_bounce_launch(b,c,get_spec('padel'))
    assert result['reason']==reason
    assert result['metric_speed_kmh'] is result['event_type'] is None


@pytest.mark.parametrize('case',json.loads((Path(__file__).parent/'fixtures/amateur_bounce_launch.json').read_text())['cases'],ids=lambda c:str(c['start_frame']))
def test_source_branches_enforce_exact_change_limit_without_publishing_speed(case):
    b=[(np.array(v['times_s']),np.array(v['pixels'])) for v in case['branches']]
    r=fit_bounce_launch(b,case['calibration'],get_spec('padel'),tangential_tolerance_mps=.5)
    assert r['reason'] is None
    assert r['metric_speed_kmh'] is r['event_type'] is None
    assert r['best']['rms_px']<1.
    for fit in r['fits']:
        assert fit['horizontal_velocity_change_mps']<=.5+1e-12
        assert b[0][0][-1]<fit['bounce_time_s']<b[1][0][0]
        assert b[1][0][-1]<fit['hit_time_s']<b[2][0][0]


def test_failed_optimizer_attempts_cannot_be_selected(monkeypatch):
    from types import SimpleNamespace
    from courtlens.models_ml import bounce_launch
    monkeypatch.setattr(bounce_launch,'least_squares',lambda fun,x0,**kwargs:SimpleNamespace(x=x0,success=False))
    b,_=synthetic()
    r=fit_bounce_launch(b,cal(),get_spec('padel'))
    assert r['reason']=='no_converged_hypothesis' and r['best'] is None
    assert len(r['fits'])==27
    assert r['metric_speed_kmh'] is r['event_type'] is None


def moving_context(truth, offset=0.):
    times=np.arange(.50,.83,.04)+offset
    # Off-center valid hit: there must be no attraction to contextual feet.
    feet=np.column_stack((truth['hit'][0]-.5+(times-truth['th'])*.2,
                          truth['hit'][1]-.3+(times-truth['th'])*.1))
    return dict(times_s=times.tolist(),feet_court=feet.tolist(),time_interval=[.53+offset,.79+offset])


@pytest.mark.parametrize('tolerance',[None,0.,.5])
def test_exact_moving_reach_region_recovers_off_center_projectile(tolerance):
    b,truth=synthetic(sideways_change=0.);context=moving_context(truth);original=copy.deepcopy(context)
    r=fit_bounce_launch(b,cal(),get_spec('padel'),tangential_tolerance_mps=tolerance,
                       player_context=context,reach_radius_m=1.)
    assert r['reason'] is None and r['best']['rms_px']<1e-5
    np.testing.assert_allclose(r['best']['hit_xyz'],truth['hit'],atol=1e-4)
    np.testing.assert_allclose(r['best']['outgoing_velocity'],truth['outgoing'],atol=1e-4)
    assert context==original
    for f in r['fits']:
        feet=np.array([np.interp(f['hit_time_s'],context['times_s'],np.array(context['feet_court'])[:,j]) for j in (0,1)])
        assert np.linalg.norm(np.array(f['hit_xyz'])[:2]-feet)<=1.+1e-12
        assert f['reach_violation_m']<=1e-12
        if tolerance is not None:assert f['horizontal_velocity_change_mps']<=tolerance+1e-12
    assert r['metric_speed_kmh'] is r['event_type'] is None


@pytest.mark.parametrize('fault',['missing_context','missing_radius','negative_radius','nan_radius','short_interval','missing_endpoint','context_gap','nan_feet','outside_court','bad_shape'])
def test_incomplete_or_invalid_player_region_cannot_be_used(fault):
    b,truth=synthetic();ctx=moving_context(truth);radius=1.
    if fault=='missing_context':ctx=None
    if fault=='missing_radius':radius=None
    if fault=='negative_radius':radius=-1.
    if fault=='nan_radius':radius=np.nan
    if fault=='short_interval':ctx['time_interval'][1]=.78
    if fault=='missing_endpoint':ctx['times_s']=ctx['times_s'][:-1];ctx['feet_court']=ctx['feet_court'][:-1]
    if fault=='context_gap':ctx['times_s'][0]-=.2
    if fault=='nan_feet':ctx['feet_court'][0][0]=np.nan
    if fault=='outside_court':ctx['feet_court'][0][0]=11.
    if fault=='bad_shape':ctx['feet_court'][0]=[1.]
    with pytest.raises(ValueError):fit_bounce_launch(b,cal(),get_spec('padel'),player_context=ctx,reach_radius_m=radius)


def test_moving_reach_context_respects_absolute_time_origin():
    b,truth=synthetic(offset=1500.,sideways_change=0.);context=moving_context(truth,offset=1500.)
    r=fit_bounce_launch(b,cal(),get_spec('padel'),player_context=context,reach_radius_m=1.,tangential_tolerance_mps=0.)
    np.testing.assert_allclose(r['best']['outgoing_velocity'],truth['outgoing'],atol=1e-4)
    assert r['best']['hit_time_s']==pytest.approx(truth['th'],abs=1e-5)


def test_disk_coordinates_cover_center_interior_and_closed_boundary():
    from courtlens.models_ml.bounce_launch import _disk_square, _disk_xy

    angles = np.linspace(-np.pi, np.pi, 73)
    for radius in [0., 1e-12, .01, .5, .999, 1.]:
        for angle in angles:
            disk = radius*np.array([np.cos(angle), np.sin(angle)])
            square = _disk_square(disk)
            assert np.all(np.abs(square) <= 1.)
            np.testing.assert_allclose(_disk_xy(square), disk, atol=2e-8)
    for u in np.linspace(-1., 1., 31):
        for v in np.linspace(-1., 1., 31):
            assert np.linalg.norm(_disk_xy([u, v])) <= 1.+1e-15
    # Independent finite differences: both center directions remain identifiable.
    step = 1e-6
    jacobian = np.column_stack([
        (_disk_xy([step, 0.])-_disk_xy([-step, 0.]))/(2*step),
        (_disk_xy([0., step])-_disk_xy([0., -step]))/(2*step),
    ])
    np.testing.assert_allclose(jacobian, np.eye(2), atol=1e-12)


@pytest.mark.parametrize('case', json.loads(
    (Path(__file__).parent/'fixtures/amateur_coupled_disks.json').read_text()
)['cases'], ids=lambda c:c['clip_id'])
def test_previously_stalled_coupled_regions_converge_without_seed_hints(case):
    branches = [(np.array(b['times_s']), np.array(b['pixels'])) for b in case['branches']]
    result = fit_bounce_launch(
        branches, case['calibration'], get_spec('padel'),
        tangential_tolerance_mps=case['tolerance_mps'],
        player_context=case['context'], reach_radius_m=case['radius_m'],
    )
    assert result['reason'] is None and result['best']['success']
    assert result['best']['rms_px'] < 1.
    assert len(result['fits']) == 27
    assert result['metric_speed_kmh'] is result['event_type'] is None
    context = case['context']
    for fit in result['fits']:
        feet = np.array([np.interp(fit['hit_time_s'], context['times_s'],
                                  np.array(context['feet_court'])[:, j]) for j in (0, 1)])
        assert np.linalg.norm(np.array(fit['hit_xyz'])[:2]-feet) <= case['radius_m']+1e-10
        assert np.linalg.norm(np.array(fit['pre_velocity'])[:2]-
                              np.array(fit['middle_velocity'])[:2]) <= .5+1e-10


def test_complementary_chart_recovers_tight_region_and_retains_failed_attempts():
    case = json.loads((Path(__file__).parent/'fixtures/amateur_coupled_disks.json').read_text())['fallback_case']
    result = fit_bounce_launch(
        [(b['times_s'], b['pixels']) for b in case['branches']],
        case['calibration'], get_spec('padel'), tangential_tolerance_mps=.5,
        player_context=case['context'], reach_radius_m=1.,
    )
    assert len(result['fits']) == 54
    assert all(not f['success'] and f['disk_chart']=='square' for f in result['fits'][:27])
    assert all(f['disk_chart']=='polar' for f in result['fits'][27:])
    successful = [f for f in result['fits'] if f['success']]
    assert result['best'] == min(successful, key=lambda f:f['objective'])
    assert result['best']['rms_px'] < .42
    assert result['metric_speed_kmh'] is result['event_type'] is None
    for fit in result['fits']:
        assert fit['horizontal_velocity_change_mps'] <= .5+1e-12
        assert fit['reach_violation_m'] <= 1e-10
