"""Offline gravity-only hypothesis for preparation bounce, racket, then flight.

The caller supplies three separate branches of genuine observations. The floor
plane and optional bound on tangential velocity change are assumptions to test,
not contact classifications. No result is a new observation or published speed.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from courtlens.models_ml.trajectory import camera_rays

GRAVITY = np.array([0., 0., -9.81])
BALL_RADIUS_M = .033



def _disk_xy(square):
    """Map [-1,1]^2 onto the closed unit disk without a polar center singularity.

    Squared radius is u² + v² - u²v², so bounded inputs cannot leave the disk.
    The interior has no angle wrapping or redundant direction at the origin.
    """
    u, v = square
    return np.array([u*np.sqrt(1-v*v/2), v*np.sqrt(1-u*u/2)])


def _disk_square(disk):
    """Inverse disk map, rationalized to avoid cancellation near the origin."""
    x, y = disk
    def component(a, b):
        z = 2+a*a-b*b
        denominator = z+np.sqrt(max(0., z*z-8*a*a))
        return np.copysign(np.sqrt(max(0., 4*a*a/denominator)), a)
    return np.clip([component(x,y), component(y,x)], -1., 1.)


def fit_bounce_launch(branches, calibration, spec, *, tangential_tolerance_mps=None,
                     player_context=None, reach_radius_m=None):
    """Fit an offline bounce/racket hypothesis, retaining failed solver attempts.

    Try nonsingular disk coordinates first. If every attempt fails to converge,
    retry disk-constrained hypotheses with the complementary polar chart. Both
    charts use the same physical seeds, constraints, residuals and solver limits.
    Neither chart supplies observations or a measured speed.
    """
    options = dict(tangential_tolerance_mps=tangential_tolerance_mps,
                   player_context=player_context, reach_radius_m=reach_radius_m)
    result = _fit_bounce_launch(branches, calibration, spec, **options)
    has_disk = player_context is not None or (
        tangential_tolerance_mps is not None and tangential_tolerance_mps > 0)
    if result['reason'] == 'no_converged_hypothesis' and has_disk:
        fallback = _fit_bounce_launch(branches, calibration, spec, **options,
                                      disk_chart='polar')
        fallback['fits'] = result['fits']+fallback['fits']
        return fallback
    return result


def _fit_bounce_launch(branches, calibration, spec, *, tangential_tolerance_mps=None,
                      player_context=None, reach_radius_m=None, disk_chart='square'):
    """Fit drop, post-bounce preparation and post-racket observations jointly.

    Each branch is (times_s, image_xy). Contact times lie strictly in the two
    observation gaps; labels, filled points and event times are not inputs.
    The optional tangential tolerance is an exact disk constraint with no
    preference inside it. Zero is the frictionless limit, not a
    universal bounce law. Callers must verify identity, cuts and contact type,
    and evaluate sensitivity to noise, calibration, drag and this assumption.
    Optional player_context comes from player_reach_context; its interpolated
    feet bound a set of possible hit locations, not a measured ball position.
    """
    if len(branches) != 3:
        raise ValueError('three observed branches required')
    if (tangential_tolerance_mps is not None
            and (not np.isfinite(tangential_tolerance_mps) or tangential_tolerance_mps < 0)):
        raise ValueError('tangential tolerance must be finite and nonnegative')
    prepared = []
    for times, pixels in branches:
        t, xy = np.asarray(times, float), np.asarray(pixels, float)
        if (t.ndim != 1 or xy.shape != (len(t), 2)
                or not np.isfinite(t).all() or not np.isfinite(xy).all()
                or np.any(np.diff(t) <= 0)):
            raise ValueError('finite, ordered observation times and Nx2 pixels required')
        prepared.append((t, xy))
    for (t, _), minimum, duration in zip(prepared, [4, 5, 6], [.08, .12, .20]):
        if len(t) < minimum or np.ptp(t) < duration-1e-8:
            return dict(reason='insufficient_branch_support', metric_speed_kmh=None, event_type=None)
        if np.max(np.diff(t)) > .12+1e-8:
            return dict(reason='discontinuous_branch', metric_speed_kmh=None, event_type=None)
    if prepared[0][0][-1] >= prepared[1][0][0] or prepared[1][0][-1] >= prepared[2][0][0]:
        raise ValueError('branches must be temporally separate and ordered')
    gaps = [prepared[i+1][0][0]-prepared[i][0][-1] for i in (0, 1)]
    if gaps[0] > .08+1e-8 or gaps[1] > .6+1e-8:
        return dict(reason='contact_gap_unsupported', metric_speed_kmh=None, event_type=None)
    if (player_context is None) != (reach_radius_m is None):
        raise ValueError('player context and reach radius must be supplied together')
    if player_context is not None:
        if not np.isfinite(reach_radius_m) or reach_radius_m <= 0:
            raise ValueError('reach radius must be positive and finite')
        context_times = np.asarray(player_context.get('times_s'), float)
        context_feet = np.asarray(player_context.get('feet_court'), float)
        interval = np.asarray(player_context.get('time_interval'), float)
        hit_gap = [prepared[1][0][-1], prepared[2][0][0]]
        if (context_times.ndim != 1 or len(context_times) < 2
                or not np.isfinite(context_times).all() or np.any(np.diff(context_times) <= 0)
                or np.any(np.diff(context_times) > .12+1e-8)
                or context_feet.shape != (len(context_times), 2)
                or not np.isfinite(context_feet).all()
                or np.any(context_feet <= 0) or np.any(context_feet >= [spec.width, spec.length])
                or interval.shape != (2,) or not np.isfinite(interval).all()
                or not context_times[0] <= interval[0] <= hit_gap[0]
                or not hit_gap[1] <= interval[1] <= context_times[-1]):
            raise ValueError('continuous player context must cover the entire hit gap')
    error = calibration.get('pose_reproj_error_px')
    if error is not None and (not np.isfinite(error) or not 0 <= error <= 8):
        return dict(reason='poor_calibration', metric_speed_kmh=None, event_type=None)
    origin = float(prepared[0][0][0])
    times = np.concatenate([t-origin for t, _ in prepared])
    xy = np.concatenate([p for _, p in prepared])
    n0, n1 = len(prepared[0][0]), len(prepared[1][0])
    index = np.arange(len(times))
    pre, post = index < n0, index >= n0+n1
    camera, rays = camera_rays(xy, calibration)
    ray = rays[n0-1]
    if abs(ray[2]) < 1e-6:
        return dict(reason='ground_ray_unsupported', metric_speed_kmh=None, event_type=None)
    distance = (BALL_RADIUS_M-camera[2])/ray[2]
    if distance <= 0 or not np.isfinite(distance):
        return dict(reason='ground_ray_unsupported', metric_speed_kmh=None, event_type=None)
    floor_seed = camera+distance*ray
    k, rv, tv = [np.asarray(calibration[key], float) for key in ['camera_matrix', 'rvec', 'tvec']]
    distortion = np.asarray(calibration.get('dist_coeffs') or [0.]*5, float)
    rotation = cv2.Rodrigues(rv)[0]
    lo_b, hi_b = times[n0-1:n0+1]
    lo_h, hi_h = times[n0+n1-1:n0+n1+1]
    epsilon = min(1e-5, gaps[0]/100, gaps[1]/100)
    lower = np.array([-.5, -.5, -20, -20, -20, -20, -20, .01,
                      -80, -80, -50, lo_b+epsilon, lo_h+epsilon])
    upper = np.array([spec.width+.5, spec.length+.5, 20, 20, -.01, 20, 20, 20,
                      80, 80, 50, hi_b-epsilon, hi_h-epsilon])
    # Square coordinates enforce each disk exactly and avoid the polar origin
    # singularity that stalled fits when both moving reach and bounce-change
    # constraints were active. There is still no preference inside either disk.
    # At zero radius eliminate the two redundant variables entirely.
    variable_indices = np.arange(13)
    raw_lower, raw_upper = lower.copy(), upper.copy()

    def disk_bounds(radius):
        return ([-1., -1.], [1., 1.]) if disk_chart == 'square' else (
            [0., -4*np.pi], [radius, 4*np.pi])

    def disk_point(raw, radius):
        if disk_chart == 'square':
            return radius*_disk_xy(raw)
        return raw[0]*np.array([np.cos(raw[1]), np.sin(raw[1])])

    if player_context is not None:
        # Encode the hit inside a moving disk, then derive the middle velocity.
        # Unlike a penalty this cannot trade a region violation for image fit.
        raw_lower[5:7], raw_upper[5:7] = disk_bounds(reach_radius_m)
    if tangential_tolerance_mps == 0:
        variable_indices = np.array([0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        raw_lower, raw_upper = raw_lower[variable_indices], raw_upper[variable_indices]
    elif tangential_tolerance_mps is not None:
        raw_lower[2:4], raw_upper[2:4] = disk_bounds(tangential_tolerance_mps)

    def unpack(raw):
        if tangential_tolerance_mps == 0:
            parameters = np.zeros(13)
            parameters[variable_indices] = raw
        else:
            parameters = raw.copy()
        if player_context is not None:
            feet = feet_at(parameters[12])
            hit_xy = feet+disk_point(parameters[5:7], reach_radius_m)
            parameters[5:7] = (hit_xy-parameters[:2])/(parameters[12]-parameters[11])
        if tangential_tolerance_mps == 0:
            parameters[2:4] = parameters[5:7]
        elif tangential_tolerance_mps is not None:
            parameters[2:4] = parameters[5:7]+disk_point(raw[2:4], tangential_tolerance_mps)
        return parameters

    def feet_at(relative_time):
        return np.array([np.interp(relative_time, context_times-origin, context_feet[:, j])
                         for j in (0, 1)])

    def pack(parameters):
        raw = parameters.copy()
        if tangential_tolerance_mps is not None and tangential_tolerance_mps != 0:
            delta = raw[2:4]-raw[5:7]
            norm = np.linalg.norm(delta)
            unit = delta/norm if norm > 0 else np.array([1., 0.])
            raw[2:4] = (_disk_square(.5*unit) if disk_chart == 'square' else
                        [tangential_tolerance_mps/2, np.arctan2(delta[1], delta[0])])
        if player_context is not None:
            hit_xy = parameters[:2]+parameters[5:7]*(parameters[12]-parameters[11])
            delta = hit_xy-feet_at(parameters[12])
            raw[5:7] = (_disk_square(delta/max(reach_radius_m, np.linalg.norm(delta)/.9))
                        if disk_chart == 'square' else
                        [min(np.linalg.norm(delta), .9*reach_radius_m), np.arctan2(delta[1], delta[0])])
        if tangential_tolerance_mps == 0:
            raw = raw[variable_indices]
        margin = np.minimum(epsilon/10, (raw_upper-raw_lower)/100)
        return np.clip(raw, raw_lower+margin, raw_upper-margin)

    def state(parameters):
        bounce = np.r_[parameters[:2], BALL_RADIUS_M]
        tb, th = parameters[11:13]
        elapsed = th-tb
        hit = bounce+parameters[5:8]*elapsed+.5*GRAVITY*elapsed**2
        dt = times-tb
        points = bounce+np.where(pre[:, None], parameters[2:5], parameters[5:8])*dt[:, None]
        points += .5*GRAVITY*dt[:, None]**2
        dt = times[post]-th
        points[post] = hit+parameters[8:11]*dt[:, None]+.5*GRAVITY*dt[:, None]**2
        return points, hit

    def residual(raw):
        parameters = unpack(raw)
        points, hit = state(parameters)
        projected = cv2.projectPoints(points, rv, tv, k, distortion)[0].reshape(-1, 2)
        depth = (points@rotation.T+tv.reshape(3))[:, 2]
        result = np.r_[(projected-xy).ravel(), 100*np.minimum(points[:, 2]-BALL_RADIUS_M, 0),
                       100*np.minimum(depth-.1, 0), 100*min(hit[2]-BALL_RADIUS_M, 0),
                       100*max(hit[2]-4, 0)]
        return result

    fits = []
    for bounce_fraction in (.25, .5, .75):
        for hit_fraction in (.2, .5, .8):
            for height in (.4, .8, 1.2):
                tb = lo_b+bounce_fraction*(hi_b-lo_b)
                th = lo_h+hit_fraction*(hi_h-lo_h)
                dt = th-tb
                between = np.array([0., 0., (height-BALL_RADIUS_M+.5*9.81*dt**2)/dt])
                hit = floor_seed+between*dt+.5*GRAVITY*dt**2
                velocities = []
                for mask, point, contact in [(pre, floor_seed, tb), (post, hit, th)]:
                    delta = times[mask]-contact
                    r = rays[mask]
                    projectors = np.eye(3)[None]-r[:, :, None]*r[:, None, :]
                    a = (projectors*delta[:, None, None]).reshape(-1, 3)
                    b = np.einsum('nij,nj->ni', projectors,
                                  camera-point-.5*GRAVITY*delta[:, None]**2).ravel()
                    velocities.append(np.linalg.lstsq(a, b, rcond=None)[0])
                seed = np.r_[floor_seed[:2], velocities[0], between, velocities[1], tb, th]
                solution = least_squares(residual, pack(seed),
                    bounds=(raw_lower, raw_upper), x_scale='jac', max_nfev=600)
                p = unpack(solution.x)
                points, hit = state(p)
                uv = cv2.projectPoints(points, rv, tv, k, distortion)[0].reshape(-1, 2)
                errors = np.linalg.norm(uv-xy, axis=1)
                change = float(np.linalg.norm(p[2:4]-p[5:7]))
                fits.append(dict(disk_chart=disk_chart, success=bool(solution.success), objective=float(sum(residual(solution.x)**2)),
                    rms_px=float(np.sqrt(np.mean(errors**2))), max_error_px=float(max(errors)),
                    bounce_time_s=float(origin+p[11]), hit_time_s=float(origin+p[12]),
                    bounce_xyz=np.r_[p[:2], BALL_RADIUS_M].tolist(), hit_xyz=hit.tolist(),
                    pre_velocity=p[2:5].tolist(), middle_velocity=p[5:8].tolist(),
                    outgoing_velocity=p[8:11].tolist(), horizontal_velocity_change_mps=change,
                    tangential_violation_mps=(max(0., change-tangential_tolerance_mps)
                                             if tangential_tolerance_mps is not None else None),
                    vertical_restitution=float(p[7]/-p[4]),
                    reach_violation_m=(max(0., float(np.linalg.norm(hit[:2]-feet_at(p[12])))-reach_radius_m)
                                       if player_context is not None else None),
                    diagnostic_speed_kmh=float(3.6*np.linalg.norm(p[8:11])),
                    on_parameter_bound=bool(np.any(np.minimum(solution.x-raw_lower, raw_upper-solution.x) < 1e-4)),
                    on_timing_bound=bool(np.any(np.minimum(p[11:]-lower[11:], upper[11:]-p[11:]) < 1e-4))))
    converged = [fit for fit in fits if fit['success']]
    return dict(reason=None if converged else 'no_converged_hypothesis',
        source='joint_bounce_hypothesis', metric_speed_kmh=None, event_type=None,
        tangential_tolerance_mps=tangential_tolerance_mps, fits=fits,
        reach_radius_m=reach_radius_m,
        best=min(converged, key=lambda fit: fit['objective']) if converged else None)
