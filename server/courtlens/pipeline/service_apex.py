"""Experimental rejection of airborne wall hypotheses after observed serves.

A complete observed service sequence and checked flight support an alternative
free-flight explanation. Fitted positions only test that hypothesis; they never
become ball observations or numerical speed truth.
"""
import cv2
import numpy as np

from courtlens.models_ml.flight import fit_flight, simulate_flight
from courtlens.pipeline.boundary_launch import fit_with_boundary_context
from courtlens.pipeline.boundary_service_context import boundary_services
from courtlens.pipeline.flight_selection import select_flights
from courtlens.pipeline.service_sequence import service_sequences
from courtlens.pipeline.trajectory import observation_spans, track_observations


def filter_service_apexes(events, track, candidates, pframes, stride, calibration,
                          spec, boundary_proposals=(), *, diagnostics=None):
    if (not track.get('points_raw') or 'segments' not in track or spec.sport != 'padel'
            or not calibration or spec.serve_min_from_net is None):
        return events, []
    scale = track['width']/1920.
    error = calibration.get('pose_reproj_error_px')
    if (not np.isfinite(scale) or scale <= 0 or error is None or not np.isfinite(error)
            or not 0 <= error/scale <= 8
            or any(calibration.get(k) is None for k in ['camera_matrix','rvec','tvec'])):
        return events, []
    bounded = {**track, 'break_frames': list(track.get('break_frames', []))
               + list(track.get('identity_break_frames', []))}
    times, pixels, observed = track_observations(bounded)
    spans = observation_spans(bounded, len(times))
    services = {s['frame']: s for s in service_sequences(events, bounded, pframes,
        stride, spec.length/2, spec.serve_min_from_net)}
    services.update({s['frame']: s for s in boundary_services(events, bounded, candidates,
        pframes, stride, boundary_proposals, spec.length/2, spec.serve_min_from_net)})
    ordered = sorted(events, key=lambda e: e['frame']); audit = []
    radius = max(4, round(.16*track['fps']))
    for index, wall in enumerate(ordered):
        f = wall['frame']; confidence = wall.get('confidence')
        if (wall['type'] != 'wall_bounce' or wall.get('source', 'auto') != 'auto'
                or confidence is None or not np.isfinite(confidence) or confidence > .7 or index == 0):
            continue
        launch = ordered[index-1]; h = launch['frame']
        if (launch['type'] != 'hit' or launch.get('source','auto') != 'auto' or h not in services
                or not .16 <= times[f]-times[h] <= .8):
            continue
        diag = dict(frame=f, launch_frame=h, reason='incomplete_observed_apex')
        if diagnostics is not None: diagnostics.append(diag)
        first, last = f-radius, f+radius
        if (first <= h+2 or not any(a <= h+1 and last <= b for a,b in spans)
                or not observed[h+1:last+1].all()
                or any(e is not launch and e is not wall and h <= e['frame'] <= last for e in ordered)):
            continue
        frames = np.arange(first,last+1); xy = pixels[frames]
        incoming, outgoing = xy[radius]-xy[0], xy[-1]-xy[radius]
        if not (incoming[1] < -2*scale and outgoing[1] > 2*scale
                and incoming[0]*outgoing[0] > 0
                and min(np.linalg.norm(incoming),np.linalg.norm(outgoing)) >= 8*scale):
            diag['reason'] = 'not_airborne_image_apex'; continue
        dt = times[frames]-times[f]
        design = np.column_stack([np.ones(len(dt)),dt,dt*dt,dt**3])
        residual = np.linalg.norm(design@np.linalg.lstsq(design,xy,rcond=None)[0]-xy,axis=1)
        if np.sqrt(np.mean(residual**2)) > 1.5*scale or max(residual) > 3*scale:
            diag['reason'] = 'irregular_apex'; continue
        alternative_events = [e for e in ordered if e is not wall]
        choices = [s for s in select_flights(bounded, alternative_events) if s['hit_frame'] == h]
        if len(choices) != 1 or choices[0]['reason'] or choices[0]['frames'][-1] < f+3:
            diag['reason'] = 'insufficient_post_apex_flight'; continue
        fit = fit_with_boundary_context(bounded, choices[0], launch, alternative_events,
            pframes, stride, calibration, spec, experimental_service_boundaries=True)
        result = fit['result']; stability = result.get('launch_stability', {})
        continuity = result.get('boundary_launch', result.get('launch_continuity', {}))
        diag.update(reason='unchecked_or_unstable_launch', candidate_kmh=result.get('speed_kmh'),
                    stability_status=stability.get('status'))
        if (result.get('reason') or result.get('speed_kmh') is None
                or not continuity.get('checked') or continuity.get('reason')
                or not stability.get('checked') or stability.get('status') != 'stable'):
            continue
        # Refit the same short suffixes to examine geometric sensitivity too.
        # Shared observations mean these are not independent measurements.
        selected = fit['selection']; geometries = []
        for selected_frames in [selected['frames']] + [v['frames'] for v in stability['alternatives']]:
            fs = np.asarray(selected_frames)
            r = fit_flight(times[fs], pixels[fs], calibration, spec, contact_time=times[h])
            if (r.get('reason') or r.get('speed_kmh') is None
                    or r['rms_px'] > 1.5*scale or r['max_error_px'] > 3*scale): break
            path = simulate_flight(times[np.arange(h,last+1)]-times[h],r['p0'],r['v0'],r['drag_coefficient'])
            distance = np.min(np.column_stack([path[:,0],spec.width-path[:,0],path[:,1],spec.length-path[:,1]]))
            projected = cv2.projectPoints(path[first-h:],np.asarray(calibration['rvec'],float),
                np.asarray(calibration['tvec'],float),np.asarray(calibration['camera_matrix'],float),
                np.asarray(calibration.get('dist_coeffs') or [0.]*5,float))[0].reshape(-1,2)
            errors = np.linalg.norm(projected-xy,axis=1)
            if (not np.isfinite(path).all() or distance < 1 or min(path[first-h:,2]) < .5
                    or max(errors) > 3*scale): break
            geometries.append(dict(frames=selected_frames, nearest_wall_m=float(distance),
                min_apex_height_m=float(min(path[first-h:,2])), max_apex_error_px=float(max(errors)),
                path=path.tolist(), speed_kmh=r['speed_kmh']))
        diag['reason'] = 'geometric_alternative_unverified'
        if len(geometries) != 1+len(stability['alternatives']): continue
        spread = max(float(np.max(np.linalg.norm(np.asarray(g['path'])-geometries[0]['path'],axis=1))) for g in geometries)
        diag['max_path_difference_m'] = spread
        if spread > .5: continue
        diag['reason'] = 'observed_service_and_stable_airborne_apex'
        audit.append(dict(diag, service_context=services[h], previous_event=dict(wall),
            selection=selected, result=result, geometry_checks=geometries,
            observed_support=[dict(frame=g,time_s=float(times[g]),xy=pixels[g].tolist()) for g in range(h+1,last+1)],
            reference_inputs_used=False))
    removed = {r['frame'] for r in audit}
    return [e for e in events if not(e['frame'] in removed and e['type']=='wall_bounce'
                                    and e.get('source','auto')=='auto')], audit
