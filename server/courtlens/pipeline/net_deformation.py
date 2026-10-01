"""Offline net-motion evidence for collisions followed by lost ball tracks.

This uses decoded source pixels, not generated ball observations. It is a
development heuristic: shadows, wind and untracked people remain confounders.
Keep it opt-in until broader source-reviewed controls establish reliability.
"""
import cv2
import numpy as np

from courtlens.pipeline.contact_context import nearby_players
from courtlens.pipeline.net_contact import projected_net, separated_from_rackets
from courtlens.pipeline.trajectory import observation_spans


def track_end_candidates(track, polygon, pframes, stride):
    points, accepted = track['points_raw'], track['accepted']
    fps, scale = float(track['fps']), track['width']/1920.
    radius, after = max(2, round(.2*fps)), max(2, round(.12*fps))
    candidates = []
    for start, end in observation_spans(track,len(points)):
        if end-radius < start or end+after >= len(points):
            continue
        if not accepted[end] or points[end] is None:
            continue
        if cv2.pointPolygonTest(polygon,tuple(map(float,points[end])),True) < -6*scale:
            continue
        if sum(accepted[end+1:end+after+1]) >= .5*after:
            continue
        if any(abs(c-end) <= fps for c in track.get('break_frames',[])):
            continue
        frames = [g for g in range(end-radius,end+1) if accepted[g] and points[g] is not None]
        if len(frames) < .8*(radius+1):
            continue
        xy = np.asarray([points[g] for g in frames],float)
        if not np.isfinite(xy).all():
            continue
        speed = float(np.linalg.norm(xy[-1]-xy[0])*fps/(frames[-1]-frames[0]))
        if speed < 150*scale:
            continue
        nearest = separated_from_rackets(points[end],nearby_players(pframes,end,stride))
        if nearest is None:
            continue
        candidates.append(dict(frame=end,incoming_speed_px_s=speed,
            nearest_wrist_body_heights=nearest,observed_frames=frames))
    return candidates


def measure_net_motion(images, first, anchor, fps, scale, polygon, points, player_boxes):
    """Measure local net changes, excluding ball/player pixels and global motion.

    Images must be consecutive uint8 grayscale frames from a fixed camera.
    Returns an inferred contact frame (one nominal video step before visible
    deformation) and a reviewable audit; missing evidence causes abstention.
    """
    empty = dict(reason='insufficient_image_evidence',scores=[])
    if len(images) < 6 or any(im is None for im in images):
        return None, empty
    shape = images[0].shape
    if (len(shape) != 2 or any(im.shape != shape or im.dtype != np.uint8 for im in images)
            or len(points) != len(images) or len(player_boxes) != len(images)):
        return None, empty
    anchor_index = anchor-first
    if not 0 <= anchor_index < len(points) or points[anchor_index] is None:
        return None, empty
    h,w = shape
    net = np.zeros(shape,np.uint8)
    cv2.fillPoly(net,[np.round(polygon).astype(np.int32)],1)
    local = net.copy()
    x = points[anchor_index][0]
    local[:,:max(0,round(x-110*scale))] = 0
    local[:,max(0,round(x+110*scale)):] = 0
    pad = max(1,round(20*scale))
    control = 1-cv2.dilate(net,np.ones((2*pad+1,2*pad+1),np.uint8))
    # Union over time also removes where a player stood in the reference.
    for boxes in player_boxes:
        for box in boxes:
            a,b,c,d = map(round,box)
            for mask in (local,control):
                cv2.rectangle(mask,(a-pad,b-pad),(c+pad,d+pad),0,-1)
    # Exclude the entire observed ball path, including the reference images.
    for point in points:
        if point is not None and np.isfinite(point).all():
            for mask in (local,control):
                cv2.circle(mask,tuple(map(round,point)),max(1,round(12*scale)),0,-1)
    local,control = local.astype(bool),control.astype(bool)
    audit = dict(reason='no_localized_net_motion',local_pixels=int(local.sum()),
        control_pixels=int(control.sum()),scores=[])
    if local.sum() < 2000*scale*scale or control.sum() < .15*h*w:
        audit['reason'] = 'insufficient_unoccluded_net'
        return None,audit
    reference = np.median(images[:3],axis=0).astype(np.int16)
    for i,im in enumerate(images):
        delta = im.astype(np.int16)-reference
        # Exposure drift alone must not count as cloth movement.
        delta = np.abs(delta-float(np.median(delta[control])))
        audit['scores'].append(dict(frame=first+i,
            local_changed_fraction=float(np.mean(delta[local] > 12)),
            control_changed_fraction=float(np.mean(delta[control] > 12))))
    baseline_count = max(3,round(.2*fps))
    if any(s['local_changed_fraction'] > .015 for s in audit['scores'][:baseline_count]):
        audit['reason'] = 'net_already_moving'
        return None,audit
    stable = [s['control_changed_fraction'] <= .02 for s in audit['scores']]
    active = [ok and s['local_changed_fraction'] >= max(.05,5*s['control_changed_fraction'])
              for s,ok in zip(audit['scores'],stable)]
    support = max(2,round(.08*fps))
    for i in range(baseline_count,len(images)-support+1):
        if not all(active[i:i+support]):
            continue
        onset = first+i
        if not anchor-round(.32*fps) <= onset <= anchor+round(.08*fps):
            continue
        if not all(stable[:i+support]):
            audit['reason'] = 'background_motion'
            return None,audit
        frame = onset-max(1,round(.04*fps))
        j = frame-first
        if j < 0 or points[j] is None:
            continue
        if cv2.pointPolygonTest(polygon,tuple(map(float,points[j])),True) < -6*scale:
            continue
        audit.update(reason='localized_net_deformation',onset_frame=onset,frame=frame)
        return frame,audit
    return None,audit


def propose_net_deformations(track, calibration, spec, pframes, stride, read_frames, events=()):
    """Source reader accepts inclusive [first,last], returning grayscale images."""
    if (not calibration or not pframes or track.get('accepted') is None
            or not track.get('points_raw')
            or any(k not in calibration for k in ('camera_matrix','rvec','tvec'))):
        return [],[]
    error = calibration.get('pose_reproj_error_px')
    if error is not None and (not np.isfinite(error) or error > 8):
        return [],[]
    polygon = projected_net(calibration,spec)
    if not np.isfinite(polygon).all():
        return [],[]
    fps,scale = float(track['fps']),track['width']/1920.
    points = track['points_raw']; proposals,audits = [],[]
    for candidate in track_end_candidates(track,polygon,pframes,stride):
        anchor = candidate['frame']
        first,last = anchor-round(.48*fps),anchor+round(.24*fps)
        if first < 0 or last >= len(points):
            continue
        # Raw rejected candidates never become accepted observations here.
        observed = [points[g] if track['accepted'][g] else None for g in range(first,last+1)]
        players = [nearby_players(pframes,g,stride) for g in range(first,last+1)]
        if any(len(ps) < 3 for ps in players):
            audits.append(dict(candidate=candidate,reason='missing_player_context'))
            continue
        images = read_frames(first,last)
        if len(images) != last-first+1:
            audits.append(dict(candidate=candidate,reason='incomplete_video_window'))
            continue
        frame,audit = measure_net_motion(images,first,anchor,fps,scale,polygon,observed,
            [[p['box'] for p in ps] for ps in players])
        audit.update(candidate=candidate,first_frame=first,last_frame=last)
        audits.append(audit)
        if frame is None:
            continue
        if separated_from_rackets(points[frame],nearby_players(pframes,frame,stride)) is None:
            audit['reason'] = 'racket_context_at_onset'
            continue
        if any(abs(e['frame']-frame) <= round(.12*fps) for e in list(events)+proposals):
            audit['reason'] = 'existing_event_at_onset'
            continue
        proposals.append(dict(frame=frame,type='net_contact',confidence=.55,source='auto'))
    return proposals,audits
