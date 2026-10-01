"""Experimental side-wall typing from an observed turn and player clearance."""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def side_wall_point(point, calibration, spec):
    if (not calibration or not calibration.get('camera_matrix')
            or calibration.get('pose_reproj_error_px') is None
            or not 0<=calibration['pose_reproj_error_px']<=10):return None
    k=np.asarray(calibration['camera_matrix'],float)
    dist=np.asarray(calibration.get('dist_coeffs') or [0,0,0,0,0],float)
    rv=np.asarray(calibration['rvec'],float);tv=np.asarray(calibration['tvec'],float)
    rotation=cv2.Rodrigues(rv)[0];camera=-rotation.T@tv.reshape(3)
    uv=cv2.undistortPoints(np.asarray(point,float).reshape(1,1,2),k,dist,P=k).reshape(2)
    direction=rotation.T@(np.linalg.inv(k)@np.r_[uv,1.])
    candidates=[]
    for wall in spec.wall_planes:
        if abs(wall.normal[0])<.5:continue
        normal=np.asarray(wall.normal,float);origin=np.asarray(wall.origin,float)
        denom=normal@direction
        if abs(denom)<1e-8:continue
        distance=normal@(origin-camera)/denom
        xyz=camera+distance*direction
        if distance<=0 or not (.5<xyz[1]<spec.length-.5 and .15<xyz[2]<wall.height-.15):continue
        projected=cv2.projectPoints(np.asarray([xyz,xyz+.1*normal]),rv,tv,k,dist)[0].reshape(-1,2)
        inward=projected[1]-projected[0]
        if np.linalg.norm(inward)<1:continue
        candidates.append(dict(wall_id=wall.id,point=xyz.tolist(),inward_image=(inward/np.linalg.norm(inward)).tolist()))
    return candidates[0] if len(candidates)==1 else None


def _fit_turn(points, frame, count, fps, scale, inward):
    frames=list(range(frame-count,frame))+list(range(frame+1,frame+count+1))
    xy=np.asarray([points[j] for j in frames]);offsets=np.asarray(frames)-frame
    if not np.isfinite(xy).all():return None
    def fit(c):
        ts=(offsets-c)/fps;post=np.maximum(ts,0)
        d=np.column_stack([np.ones(len(ts)),ts,ts*ts,post,post*post])
        coef=np.linalg.lstsq(d,xy,rcond=None)[0];errors=np.linalg.norm(d@coef-xy,axis=1)
        return float(errors@errors),coef,errors
    opt=minimize_scalar(lambda c:fit(c)[0],bounds=(-1,1),method='bounded')
    if not opt.success or abs(opt.x)>.95:return None
    sse,coef,errors=fit(opt.x)
    ts=(offsets-opt.x)/fps;smooth=np.column_stack([np.ones(len(ts)),ts,ts*ts])
    smooth_sse=float(np.sum((smooth@np.linalg.lstsq(smooth,xy,rcond=None)[0]-xy)**2))
    incoming=float(coef[1]@inward);outgoing=float((coef[1]+coef[3])@inward)
    if (np.sqrt(sse/len(frames))>1.5*scale or errors.max()>3*scale
            or smooth_sse<4*max(sse,scale*scale)
            or incoming>=-9.6*scale or outgoing<96*scale or outgoing-incoming<192*scale):return None
    return dict(subframe=float(frame+opt.x),point=coef[0].tolist(),observed_frames=frames,
        rms_px=float(np.sqrt(sse/len(frames))),smooth_to_turn_sse_ratio=smooth_sse/max(sse,1e-9),
        incoming_normal_px_s=incoming,outgoing_normal_px_s=outgoing)


def _distant_body_clearance(point, player, image_size):
    """Conservative image-space fallback for an obscured wrist.

    Require a complete, upright body and a full body-height gap outside its
    box. This is a reach heuristic, not a measured three-dimensional distance.
    Confident wrists near the ball still veto the fallback in the caller.
    """
    box=np.asarray(player.get('box',[]),float)
    if box.shape!=(4,) or not np.isfinite(box).all():return None
    x0,y0,x1,y1=box; width,height=image_size
    if not (0<x0<x1<width-1 and 0<y0<y1<height-1):return None
    body_height=y1-y0; kps=player.get('kps',[])
    if len(kps)<17:return None
    anchors=np.asarray([kps[j] for j in (5,6,15,16)],float)
    if anchors.shape!=(4,3) or not np.isfinite(anchors).all() or np.any(anchors[:,2]<.7):return None
    if np.min(anchors[2:,1])-np.max(anchors[:2,1])<.55*body_height:return None
    if np.any(anchors[:,:2]<box[:2]) or np.any(anchors[:,:2]>box[2:]):return None
    distance=float(np.linalg.norm(np.asarray(point)-np.clip(point,box[:2],box[2:]))/body_height)
    return distance if distance>1 else None


def _bounded_wall_turn(points, ok, frame, count, fps, scale, inward, spans, events, event):
    """Allow an adjacent fitting window, without moving the event timestamp.

    The original window wins when supported. Otherwise adjacent windows must
    agree, remain within 0.75 frames of the event, and use observed points from
    one identity with no neighboring contact. No derivative threshold changes.
    """
    alternatives=[]
    for center in (frame,frame-1,frame+1):
        lo,hi=center-count-1,center+count+1
        if not any(a<=lo and hi<=b for a,b in spans):continue
        if any(e is not event and lo<=e['frame']<=hi for e in events):continue
        if not all(ok[j] and points[j] is not None for j in range(lo,hi+1)):continue
        incoming=np.asarray(points[center-1])-points[center-count]
        outgoing=np.asarray(points[center+count])-points[center+1]
        if incoming@inward>=-2*scale or outgoing@inward<=2*scale:continue
        fits=[_fit_turn(points,center,n,fps,scale,inward) for n in (count,count+1)]
        if (any(fit is None for fit in fits) or abs(fits[0]['subframe']-fits[1]['subframe'])>.5
                or abs(np.mean([fit['subframe'] for fit in fits])-frame)>.75
                or np.linalg.norm(np.asarray(fits[0]['point'])-fits[1]['point'])>5*scale):continue
        if center==frame:return fits
        alternatives.append(fits)
    if not alternatives:return None
    flattened=[fit for pair in alternatives for fit in pair]
    if np.ptp([fit['subframe'] for fit in flattened])>.5:return None
    if any(np.linalg.norm(np.asarray(a['point'])-b['point'])>5*scale
           for a in flattened for b in flattened):return None
    return flattened


def retype_side_wall_hits(events, track, pframes, calibration, spec, stride=3):
    """Retype an existing automatic hit; geometry alone is never sufficient.

    Two bounded turn fits must agree, observed motion must reverse along the
    projected inward wall normal, and four visible players must be clear both
    in image space and under the wall-contact location hypothesis. IDs are not
    required for otherwise visible players. A complete upright body far outside
    racket reach can substitute for an obscured wrist. Human events are preserved.
    """
    points=track.get('points_raw') or track['points'];ok=track.get('accepted')
    if ok is None:return []
    fps=track['fps'];scale=track['width']/1920.;count=max(4,round(.08*fps))
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    spans=observation_spans(bounded,len(points));audit=[]
    for event in events:
        f=event['frame']
        if event['type']!='hit' or event.get('source','auto')!='auto' or not 0<=f<len(points):continue
        lo,hi=f-count-1,f+count+1
        if not any(a<=lo and hi<=b for a,b in spans):continue
        if any(e is not event and lo<=e['frame']<=hi for e in events):continue
        if not all(ok[j] and points[j] is not None for j in range(lo,hi+1)):continue
        wall=side_wall_point(points[f],calibration,spec)
        if wall is None:continue
        clearances=[]
        for j in range(f-max(1,round(.04*fps)),f+max(1,round(.04*fps))+1):
            players=nearby_players(pframes,j,stride)
            if len(players)!=4:break
            distances=[]
            for player in players:
                feet=player.get('feet_court');wrists=player.get('kps',[])[9:11]
                if player.get('conf',0)<.7 or feet is None or not np.isfinite(feet).all():break
                image_distance=racket_distance(points[j],player)
                court_distance=float(np.linalg.norm(np.asarray(feet)-wall['point'][:2]))
                if (image_distance is not None and image_distance<=.35) or court_distance<=2.5:break
                body_clearance=None
                if len(wrists)!=2 or any(k[2]<.7 for k in wrists):
                    body_clearance=_distant_body_clearance(points[j],player,(track['width'],track['height']))
                    if body_clearance is None:break
                elif image_distance is None:break
                distances.append(dict(image_body_heights=image_distance,court_m=court_distance,
                    body_box_clearance=body_clearance))
            if len(distances)!=4:break
            clearances.append(dict(frame=j,players=distances))
        if len(clearances)!=2*max(1,round(.04*fps))+1:continue
        inward=np.asarray(wall['inward_image'])
        fits=_bounded_wall_turn(points,ok,f,count,fps,scale,inward,spans,events,event)
        if fits is None:continue
        before=dict(event);event.update(type='wall_bounce',confidence=min(event.get('confidence',.7),.7),
                                       court_x=wall['point'][0],court_y=wall['point'][1])
        event.pop('player',None);event.pop('player_id',None)
        audit.append(dict(frame=f,previous_type='hit',type='wall_bounce',previous_event=before,
            wall=wall,fits=fits,player_clearance=clearances,source='inferred',
            reason='observed_side_wall_turn_clear_of_players'))
    return audit
