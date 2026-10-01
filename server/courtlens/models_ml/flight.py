"""Offline fit of an already separated, visually reviewed free-flight interval.

Gravity and quadratic drag are explicit assumptions. Spin, collisions and camera
motion are not modeled. Image agreement alone is not a speed-accuracy guarantee.
Nothing in this module writes or selects production Shot speeds.
"""
import cv2
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from courtlens.models_ml.trajectory import camera_rays
from courtlens.models_ml.flight_walls import check_back_walls

GRAVITY = np.array([0., 0., -9.81])
DEFAULT_DRAG = .018  # same nominal assumption as the existing spin fitter


def simulate_flight(times, p0, v0, drag=DEFAULT_DRAG):
    """Continuous-time integration; times are seconds after launch, not frames."""
    times = np.asarray(times, dtype=float)
    if not len(times) or not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError('flight times must be finite, nonnegative and increasing')
    if not np.isfinite(drag) or drag < 0:
        raise ValueError('invalid drag coefficient')
    state = np.r_[p0, v0].astype(float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError('invalid launch state')
    if times[-1] == 0:
        return state[None, :3]
    def derivative(_, s):
        return np.r_[s[3:], GRAVITY-drag*np.linalg.norm(s[3:])*s[3:]]
    sol = solve_ivp(derivative, (0., times[-1]), state, t_eval=times,
                    method='DOP853', rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise ValueError('flight integration failed')
    return np.ascontiguousarray(sol.y[:3].T)


def fit_flight(times, pixels, calibration, spec, *, contact_time=0., initial_path=None,
               drag=DEFAULT_DRAG, floor_contact=None, floor_region=None,
               launch_height=None):
    """Fit only supplied genuine observations within one contact-free interval.

    A GRU path may initialize the solver; it is never a target or a depth prior.
    floor_contact is an optional (earliest, latest) absolute-time interval from
    a reviewed floor bounce. Its time is fitted within that interval; no post-
    bounce observation enters this single-flight fit. A fixed-time contact is
    supported too. The ball center is constrained to 0.033 m at contact.
    floor_region optionally bounds its image location (x1, y1, x2, y2).
    Points inside that reviewed region have zero region residual; its center is
    never treated as an observed ball. A region requires a contact-time anchor.
    launch_height optionally supplies a broad (minimum, maximum) ball-center
    height in meters at contact. It is an external contextual assumption, not a
    measured height or a target at the interval midpoint. Violations receive a
    soft penalty; conflicting fits still have to pass the image/physics gates.
    Several independent starts expose local-solution ambiguity. Callers must
    separate contacts/identities/cuts before invoking this offline experiment.
    The selected solution is checked against finite padel back walls. A failed
    wall check withholds speed; it never triggers a different depth solution.
    Low launches behind a back wall need external out-of-court context and are
    unsupported. Side-wall openings are not modeled by this check.
    """
    times, pixels = np.asarray(times, float), np.asarray(pixels, float)
    if pixels.shape != (len(times), 2) or not np.isfinite(pixels).all():
        raise ValueError('finite Nx2 observations required')
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not np.isfinite(contact_time):
        raise ValueError('invalid observation times')
    t = times-contact_time
    if len(t) and t[0] < -1e-8:
        raise ValueError('observations precede the selected contact')
    t = np.maximum(t, 0.)
    if not np.isfinite(drag) or drag < 0:
        raise ValueError('invalid drag coefficient')
    height_interval = None
    if launch_height is not None:
        height_interval = np.asarray(launch_height, float)
        if (height_interval.shape != (2,) or not np.isfinite(height_interval).all()
                or not .033 <= height_interval[0] < height_interval[1] <= 8.):
            raise ValueError('launch height must be a finite ordered interval within 0.033–8 m')
    if len(t) < 8 or np.ptp(t) < .24-1e-8:
        return {'speed_kmh': None, 'reason': 'insufficient_flight_support'}
    if t[0] > .12+1e-8 or t[-1] > 2.4+1e-8:
        return {'speed_kmh': None, 'reason': 'contact_or_interval_unsupported'}
    floor_interval = None
    variable_floor_time = False
    if floor_contact is not None:
        floor_interval = np.asarray(floor_contact, float)
        if (floor_interval.shape != (2,) or not np.isfinite(floor_interval).all()
                or floor_interval[1] < floor_interval[0]):
            raise ValueError('floor contact must be a finite ordered time interval')
        floor_interval = floor_interval-contact_time
        if floor_interval[0] <= t[-1]+1e-8:
            raise ValueError('observations must precede the earliest possible floor contact')
        if floor_interval[1] > 2.4+1e-8:
            return {'speed_kmh': None, 'reason': 'contact_or_interval_unsupported'}
        variable_floor_time = floor_interval[1]-floor_interval[0] > 1e-9
    region = None
    if floor_region is not None:
        region = np.asarray(floor_region, float)
        if (region.shape != (4,) or not np.isfinite(region).all()
                or np.any(region[2:] <= region[:2]) or np.any(region[:2] < 0)):
            raise ValueError('floor region must be a finite ordered image rectangle')
        if floor_interval is None:
            raise ValueError('floor region requires a reviewed floor-contact interval')
    error = calibration.get('pose_reproj_error_px')
    if error is not None and (not np.isfinite(error) or error > 8):
        return {'speed_kmh': None, 'reason': 'poor_calibration'}
    camera, rays = camera_rays(pixels, calibration)
    # Gravity-only linear ray solve provides a scale-aware initialization.
    projectors = np.eye(3)[None]-rays[:, :, None]*rays[:, None, :]
    a = np.concatenate([projectors, projectors*t[:, None, None]], axis=2).reshape(-1, 6)
    b = np.einsum('nij,nj->ni', projectors, camera-.5*t[:, None]**2*GRAVITY).ravel()
    seed, *_ = np.linalg.lstsq(a, b, rcond=None)
    seeds = [seed]
    for height in (.6, 1.5, 3.):
        if abs(rays[0, 2]) < 1e-5:
            continue
        depth = (height-camera[2])/rays[0, 2]
        if depth <= 0:
            continue
        p = camera+rays*depth
        v = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t]), p, rcond=None)[0]
        seeds.append(np.r_[v[0], v[1]])
    if initial_path is not None:
        prior = np.asarray(initial_path, float)
        if prior.shape != (len(t), 3) or not np.isfinite(prior).all():
            raise ValueError('initial path must match observations')
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t, t*t]), prior, rcond=None)[0]
        seeds.append(np.r_[coef[0], coef[1]])
    k = np.asarray(calibration['camera_matrix'], float)
    rv, tv = (np.asarray(calibration[key], float) for key in ('rvec', 'tvec'))
    dist = np.asarray(calibration.get('dist_coeffs', [0.]*5), float)
    rotation = cv2.Rodrigues(rv)[0]
    lower = np.array([-2., -2., .033, -80., -80., -60.])
    upper = np.array([spec.width+2, spec.length+2, 8., 80., 80., 60.])
    if variable_floor_time:
        lower = np.r_[lower, floor_interval[0]]
        upper = np.r_[upper, floor_interval[1]]

    def floor_time(params):
        if floor_interval is None:
            return None
        return float(params[6] if variable_floor_time else floor_interval[0])

    def region_miss(point):
        uv = cv2.projectPoints(np.ascontiguousarray(point[None]), rv, tv, k, dist)[0].reshape(2)
        return uv-np.clip(uv, region[:2], region[2:]), uv

    def residual(params):
        tau = floor_time(params)
        requested = np.r_[t, tau] if tau is not None else t
        trajectory = simulate_flight(requested, params[:3], params[3:6], drag)
        p = trajectory[:len(t)]
        projected = cv2.projectPoints(p, rv, tv, k, dist)[0].reshape(-1, 2)
        depth = (p@rotation.T+tv.reshape(3))[:, 2]
        residuals = np.r_[(projected-pixels).ravel(), 100*np.minimum(p[:, 2]-.033, 0),
                          100*np.minimum(depth-.1, 0)]
        if height_interval is not None:
            residuals = np.r_[residuals, 100*(params[2]-np.clip(params[2], *height_interval))]
        if tau is not None:
            residuals = np.r_[residuals, 100*(trajectory[-1, 2]-.033)]
            if region is not None:
                residuals = np.r_[residuals, 4*region_miss(trajectory[-1])[0]]
        return residuals

    candidates = []
    for start in seeds:
        if variable_floor_time:
            start = np.r_[start, np.mean(floor_interval)]
        solution = least_squares(residual, np.clip(start, lower+1e-5, upper-1e-5),
                                 bounds=(lower, upper), x_scale='jac', max_nfev=160)
        if not solution.success:
            continue
        tau = floor_time(solution.x)
        horizon = tau if tau is not None else t[-1]
        dense_times = np.linspace(0., horizon, max(25, int(horizon*120)+1))
        p = simulate_flight(t, solution.x[:3], solution.x[3:6], drag)
        dense = simulate_flight(dense_times, solution.x[:3], solution.x[3:6], drag)
        floor_error = float(abs(dense[-1, 2]-.033)) if tau is not None else None
        region_error, impact_uv = None, None
        if region is not None:
            miss, uv = region_miss(dense[-1])
            region_error, impact_uv = float(np.linalg.norm(miss)), uv.tolist()
        approaching = tau is None or dense[-1, 2] < dense[-2, 2]
        height_error = (float(abs(solution.x[2]-np.clip(solution.x[2], *height_interval)))
                        if height_interval is not None else None)
        projected = cv2.projectPoints(p, rv, tv, k, dist)[0].reshape(-1, 2)
        err = np.linalg.norm(projected-pixels, axis=1)
        bound = np.any(np.minimum(solution.x[:6]-lower[:6], upper[:6]-solution.x[:6]) < .001*(upper[:6]-lower[:6]))
        forward = (dense@rotation.T+tv.reshape(3))[:, 2].min() > .1
        candidates.append({'params': solution.x, 'points': p, 'rms': float(np.sqrt(np.mean(err**2))),
                           'max_error': float(err.max()), 'min_height': float(dense[:, 2].min()),
                           'valid': (not bound and forward and dense[:, 2].min() >= .003 and approaching
                                     and (floor_error is None or floor_error <= .05)
                                     and (height_error is None or height_error <= .05)
                                     and (region_error is None or region_error <= 3)),
                           'height_error': height_error,
                           'back_wall_check': check_back_walls(dense_times, dense, spec),
                           'floor_time': tau, 'floor_error': floor_error, 'region_error': region_error, 'impact_uv': impact_uv,
                           'speed': float(np.linalg.norm(solution.x[3:6])*3.6)})
    if not candidates:
        return {'speed_kmh': None, 'reason': 'optimization_failed'}
    valid = [c for c in candidates if c['valid']]
    best = min(valid or candidates, key=lambda c: c['rms'])
    comparable = [c['speed'] for c in valid if c['rms'] <= best['rms']+1.]
    spread = float(np.ptp(comparable)) if comparable else None
    reason = ('nonphysical_or_bound_fit' if not valid else
              'poor_image_fit' if best['rms'] > 4 or best['max_error'] > 8 else
              'ambiguous_depth' if spread > max(10., .25*best['speed']) else None)
    # Keep the original best solution: choosing a different depth only because
    # it avoids a wall would conceal the unresolved geometric ambiguity.
    if reason is None:
        reason = best['back_wall_check']['reason']
    return {'method': ('reviewed_flight_launch_height_v4' if height_interval is not None else
                       'reviewed_flight_region_v3' if region is not None else
                       'reviewed_flight_floor_v2' if floor_interval is not None else 'reviewed_flight_physics_v1'), 'speed_kmh': best['speed'] if reason is None else None,
            'candidate_kmh': best['speed'], 'reason': reason, 'p0': best['params'][:3].tolist(),
            'v0': best['params'][3:6].tolist(), 'points_3d': best['points'].tolist(),
            'floor_contact_interval_s': list(map(float, floor_contact)) if floor_interval is not None else None,
            'fitted_floor_time_s': best['floor_time']+contact_time if best['floor_time'] is not None else None,
            'floor_residual_m': best['floor_error'],
            'floor_region_px': region.tolist() if region is not None else None,
            'floor_region_miss_px': best['region_error'], 'fitted_floor_pixel': best['impact_uv'],
            'launch_height_interval_m': height_interval.tolist() if height_interval is not None else None,
            'launch_height_miss_m': best['height_error'],
            'observations': len(t), 'duration_s': float(np.ptp(t)), 'contact_time': contact_time,
            'rms_px': best['rms'], 'max_error_px': best['max_error'], 'min_height_m': best['min_height'],
            'initializations': len(seeds), 'converged_fits': len(candidates), 'valid_fits': len(valid),
            'comparable_speed_range_kmh': spread, 'drag_coefficient': drag,
            'back_wall_check': best['back_wall_check'],
            'assumptions': ['fixed camera calibration', 'gravity plus fixed quadratic drag',
                            'no spin or contacts inside interval'] +
                           (['externally supplied launch-height interval'] if height_interval is not None else []),
            'real_speed_validated': False}
