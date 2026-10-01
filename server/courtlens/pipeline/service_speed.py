"""Opt-in publication of stable physics speeds for recovered boundary serves."""
import hashlib
import json

import numpy as np

from courtlens.pipeline.boundary_launch import fit_with_boundary_context
from courtlens.pipeline.boundary_service_context import boundary_services
from courtlens.pipeline.flight_selection import select_flights


def evaluate_service_speeds(track, candidates, events, pframes, stride,
                           calibration, spec, context):
    """Revalidate current evidence; never fall back to a ground-plane speed.

    The context enables an experimental route, not a cached numerical result.
    Every evaluation rechecks the raw feed, racket contact and outgoing flight.
    Stability is an engineering check, not calibrated numerical confidence.
    """
    if context.get('experimental_service_boundary_speeds') is not True:
        return {}
    proposals = [p for p in context.get('boundary_hits', [])
                 if p.get('evidence', {}).get('service_acceleration')]
    targets = {p['frame'] for p in proposals}
    hits = {h: [e for e in events if e['frame'] == h] for h in targets}
    targets = {h for h, es in hits.items() if len(es) == 1 and es[0]['type'] == 'hit'
               and es[0].get('source', 'auto') == 'auto'}
    rows = {h: dict(frame=h, method='boundary_service_physics_v1', speed_kmh=None,
                   status='withheld', reason='service_evidence_changed') for h in sorted(targets)}
    if not targets:
        return rows
    if spec is None or not calibration or not all(calibration.get(k) is not None
        for k in ['camera_matrix', 'rvec', 'tvec']):
        for row in rows.values(): row['reason'] = 'missing_camera_pose'
        return rows
    if spec.serve_min_from_net is None:
        return rows
    services = {c['frame']: c for c in boundary_services(events, track, candidates,
        pframes, stride, proposals, spec.length/2, spec.serve_min_from_net)}
    selections = select_flights(track, events)
    for h, row in rows.items():
        if h not in services:
            continue
        chosen = [s for s in selections if s['hit_frame'] == h]
        if len(chosen) != 1:
            row['reason'] = 'missing_or_ambiguous_flight'
            continue
        fit = fit_with_boundary_context(track, chosen[0], hits[h][0], events,
            pframes, stride, calibration, spec, experimental_service_boundaries=True)
        result = fit['result']
        stability = result.get('launch_stability', {})
        continuity = result.get('boundary_launch', {})
        speed = result.get('speed_kmh')
        row.update(service_context=services[h], selection=fit['selection'],
                   candidate_kmh=result.get('candidate_kmh', speed),
                   stability_status=stability.get('status'), result=result)
        if speed is None or not np.isfinite(speed) or speed <= 0 or result.get('reason'):
            row['reason'] = result.get('reason') or 'invalid_physics_speed'
        elif not continuity.get('checked') or continuity.get('reason') is not None:
            row['reason'] = 'unchecked_boundary_launch'
        elif not stability.get('checked') or stability.get('status') != 'stable':
            row['reason'] = 'launch_stability_'+str(stability.get('status', 'unchecked'))
        else:
            row.update(status='estimated', reason=None, speed_kmh=float(speed))
    return rows


def update_service_speeds(cdir, track, events, shots, calibration, sport):
    """Apply the explicit experimental route to Shot objects and save its audit.

    Used by both speed and spin stages so a later legacy fit/lifter cannot
    overwrite an abstention or replace this estimate. Callers persist the rows.
    """
    context_path = cdir/'event_context.json'
    audit_path = cdir/'service_speed_context.json'
    context = json.loads(context_path.read_text()) if context_path.exists() else {}
    if context.get('experimental_service_boundary_speeds') is not True:
        audit_path.unlink(missing_ok=True)
        return set()
    raw_path, players_path = cdir/'ball_raw.json', cdir/'players.json'
    raw = json.loads(raw_path.read_text()).get('candidates') if raw_path.exists() else None
    players = json.loads(players_path.read_text()) if players_path.exists() else {}
    normalized = [e if isinstance(e, dict) else e.model_dump(mode='json') for e in events]
    from courtlens.court.spec import get_spec
    spec = get_spec(sport) if sport else None
    rows = evaluate_service_speeds(track, raw, normalized,
        {int(k): v for k, v in players.get('frames', {}).items()}, players.get('stride', 3),
        calibration, spec, context)
    for shot in shots:
        if shot.hit_frame not in rows:
            continue
        speed = rows[shot.hit_frame]['speed_kmh']
        shot.speed_kmh = None
        shot.speed_kmh_3d = None if speed is None else round(speed, 1)
        # No spin/net-clearance estimate or calibrated speed confidence is
        # supplied by this model. Clear stale values from another estimator.
        shot.spin = 'unknown'
        shot.spin_confidence = 0.0
        shot.net_clearance_m = None
        shot.confidence = 0.0
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    audit = dict(experimental_service_boundary_speeds=True, shots=list(rows.values()),
        input_sha256=dict(track=digest(track), candidates=digest(raw), events=digest(normalized),
                          players=digest(players), calibration=digest(calibration), context=digest(context)),
        note='Approximate physics estimates. Only stable, checked launches are published; withheld estimates have no metric fallback. Quality is not a calibrated numerical-error probability.')
    temporary = audit_path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(audit)); temporary.replace(audit_path)
    return set(rows)
