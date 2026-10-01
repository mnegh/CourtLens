"""Experimental net-contact proposals from calibrated location and deceleration.

Image overlap with the net does not establish depth. These proposals require
an observed local impulse and separation from visible rackets as well; they
remain offline until source-reviewed crossing controls support promotion.
"""
import cv2
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def projected_net(calibration, spec):
    """Image polygon of the net face; no assertion about ball depth."""
    xs = np.linspace(.2, spec.width-.2, 33)
    world = np.array([[x,spec.length/2,spec.net_height_at(x)] for x in xs]
                     +[[x,spec.length/2,0.] for x in xs[::-1]])
    return cv2.projectPoints(world, np.asarray(calibration['rvec'],float),
        np.asarray(calibration['tvec'],float), np.asarray(calibration['camera_matrix'],float),
        np.asarray(calibration.get('dist_coeffs') or [0.]*5,float))[0].astype(np.float32)


def separated_from_rackets(point, players):
    """Return nearest confident wrist distance, or None when ambiguous."""
    if len(players) < 3:
        return None
    distances = []
    for player in players:
        d = racket_distance(point,player) if player.get('conf',0) >= .7 else None
        x1,y1,x2,y2 = player['box']; height = max(1.,y2-y1)
        if d is None:
            if x1-.5*height <= point[0] <= x2+.5*height and y1-.4*height <= point[1] <= y2+.2*height:
                return None
        else:
            distances.append(d)
    if len(distances) < 3 or min(distances) <= .6:
        return None
    return float(min(distances))


def propose_net_contacts(track, calibration, spec, pframes, stride, events=()):
    if (not calibration or not pframes or track.get('accepted') is None
            or any(k not in calibration for k in ('camera_matrix','rvec','tvec'))):
        return [], []
    error = calibration.get('pose_reproj_error_px')
    if error is not None and (not np.isfinite(error) or error > 8):
        return [], []
    points = track.get('points_raw') or track['points']
    accepted = track['accepted']
    fps, scale = float(track['fps']), track['width']/1920.
    radius = max(4, round(.16*fps))
    polygon = projected_net(calibration,spec)
    if not np.isfinite(polygon).all():
        return [], []
    t = np.arange(-radius,radius+1)/fps
    smooth = np.column_stack([np.ones(len(t)),t,t*t])
    impulse = np.column_stack([smooth,np.maximum(t,0),np.maximum(t,0)**2])
    smooth_inverse, inverse = np.linalg.pinv(smooth), np.linalg.pinv(impulse)
    proposals, audit = [], []
    for first,last in observation_spans(track,len(points)):
        for frame in range(first+radius,last-radius+1):
            if (not accepted[frame] or points[frame] is None
                    or cv2.pointPolygonTest(polygon,tuple(map(float,points[frame])),True) < -3*scale):
                continue
            if any(abs(e['frame']-frame) <= round(.12*fps) for e in list(events)+proposals):
                continue
            frames = list(range(frame-radius,frame+radius+1))
            if not all(accepted[g] and points[g] is not None for g in frames):
                continue
            xy = np.asarray([points[g] for g in frames],float)
            if not np.isfinite(xy).all():
                continue
            coef = inverse@xy
            before, after = coef[1],coef[1]+coef[3]
            incoming, outgoing = np.linalg.norm(before),np.linalg.norm(after)
            jump = np.linalg.norm(after-before)
            if (incoming < 200*scale or outgoing > .8*incoming
                    or jump < max(.3*incoming,150*scale)
                    or before[1] >= -20*scale or after[1] <= 0
                    or xy[-1,1]-xy[radius,1] < 5*scale):
                continue
            rms = float(np.sqrt(np.mean(np.sum((impulse@coef-xy)**2,axis=1))))
            smooth_rms = float(np.sqrt(np.mean(np.sum((smooth@smooth_inverse@xy-xy)**2,axis=1))))
            if rms > 2.5*scale or smooth_rms < max(1.5*rms,1.5*scale):
                continue
            nearest = separated_from_rackets(points[frame],nearby_players(pframes,frame,stride))
            if nearest is None:
                continue
            proposals.append(dict(frame=frame,type='net_contact',confidence=.55,source='auto'))
            audit.append(dict(frame=frame,reason='observed_deceleration_at_projected_net',
                source='inferred',observed_frames=frames,incoming_velocity_px_s=before.tolist(),
                outgoing_velocity_px_s=after.tolist(),relative_velocity_jump=float(jump/incoming),
                impulse_rms_px=rms,smooth_rms_px=smooth_rms,
                nearest_wrist_body_heights=nearest))
    return proposals,audit
