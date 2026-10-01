"""Conservative back-wall checks for a fitted contact-free padel flight.

This checks a reconstruction, not ball observations. Side-wall door openings
are absent from CourtSpec, so those planes cannot safely veto a flight here.
"""
import numpy as np


def check_back_walls(times, points, spec):
    """Audit launch support and passage through finite, solid back walls.

    Low launches already behind a back wall are unsupported, rather than
    declared impossible: out-of-court play needs additional source context.
    Leaving above a wall and subsequently descending outside is permitted.
    The 5 cm clearance is an engineering tolerance, not camera uncertainty.
    Callers supply a dense path including launch and any terminal anchor.
    """
    times, points = np.asarray(times, float), np.asarray(points, float)
    if (times.ndim != 1 or len(times) < 2 or points.shape != (len(times), 3)
            or not np.isfinite(times).all() or not np.isfinite(points).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('finite, ordered dense flight required')
    walls = [w for w in spec.wall_planes if w.id in ('back_near', 'back_far')]
    audit = dict(checked=bool(walls), reason=None, clearance_m=.05,
                 scope='finite back walls only; side openings unmodeled', walls=[])
    for wall in walls:
        normal = np.asarray(wall.normal, float)
        normal /= np.linalg.norm(normal)
        distances = (points-np.asarray(wall.origin))@normal
        def in_solid_extent(point):
            return .05 < point[0] < spec.width-.05 and -.05 < point[2] < wall.height-.05
        outside_launch = bool(distances[0] < -.05 and in_solid_extent(points[0]))
        crossings = []
        # Require resolved motion on both sides of the plane. A contact at an
        # endpoint or a path within the tolerance does not establish passage.
        if distances.min() < -.05 and distances.max() > .05:
            for index in np.flatnonzero((distances[:-1] < 0) != (distances[1:] < 0)):
                fraction = distances[index]/(distances[index]-distances[index+1])
                time = times[index]+fraction*(times[index+1]-times[index])
                point = points[index]+fraction*(points[index+1]-points[index])
                if times[0] < time < times[-1] and in_solid_extent(point):
                    crossings.append(dict(time_after_launch_s=float(time), xyz=point.tolist()))
        audit['walls'].append(dict(wall_id=wall.id, launch_signed_distance_m=float(distances[0]),
            min_signed_distance_m=float(distances.min()), unsupported_outside_launch=outside_launch,
            solid_crossings=crossings))
    if any(w['solid_crossings'] for w in audit['walls']):
        audit['reason'] = 'flight_crosses_back_wall'
    elif any(w['unsupported_outside_launch'] for w in audit['walls']):
        audit['reason'] = 'unsupported_launch_behind_back_wall'
    return audit
