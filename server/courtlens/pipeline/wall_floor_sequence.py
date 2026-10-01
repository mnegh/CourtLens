"""Experimental joint typing of a side-wall rebound followed by a floor bounce."""
import cv2
import numpy as np
from scipy.optimize import minimize

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans
from courtlens.pipeline.wall_contacts import side_wall_point


def _ground_point(point, calibration):
    """Intersect the ray with the floor using the same pose as the wall.

    This is a location hypothesis, not measured height. The independent planar
    homography can disagree with the pose, particularly near the far baseline.
    """
    k=np.asarray(calibration['camera_matrix'],float)
    dist=np.asarray(calibration.get('dist_coeffs') or [0,0,0,0,0],float)
    rotation=cv2.Rodrigues(np.asarray(calibration['rvec'],float))[0]
    camera=-rotation.T@np.asarray(calibration['tvec'],float).reshape(3)
    uv=cv2.undistortPoints(np.asarray(point,float).reshape(1,1,2),k,dist,P=k).reshape(2)
    direction=rotation.T@(np.linalg.inv(k)@np.r_[uv,1.])
    if abs(direction[2])<1e-8:return None
    distance=-camera[2]/direction[2]
    xyz=camera+distance*direction
    return xyz if distance>0 and np.isfinite(xyz).all() else None


def _clearance(points, frame, pframes, stride, court, fps, minimum_image):
    audit=[];radius=max(1,round(.04*fps))
    for f in range(frame-radius,frame+radius+1):
        players=nearby_players(pframes,f,stride)
        if len(players)!=4:return None
        distances=[]
        for p in players:
            wrists=p.get('kps',[])[9:11];feet=p.get('feet_court')
            if (p.get('conf',0)<.7 or feet is None or not np.isfinite(feet).all()
                    or len(wrists)!=2 or any(k[2]<.7 for k in wrists)):return None
            image_distance=racket_distance(points[f],p)
            court_distance=float(np.linalg.norm(np.asarray(feet)-court[:2]))
            if image_distance is None or image_distance<=minimum_image or court_distance<=2.5:return None
            distances.append(dict(image_body_heights=image_distance,court_m=court_distance))
        audit.append(dict(frame=f,players=distances))
    return audit


def _joint_fit(points, wall, floor, count, right, fps, scale, inward):
    frames=list(range(wall-count,wall))+list(range(wall+1,floor))+list(range(floor+1,floor+right+1))
    xy=np.asarray([points[f] for f in frames]);tt=(np.asarray(frames)-wall)/fps
    def fit(offsets):
        w,b=np.asarray(offsets)/fps;t=tt-w;pw=np.maximum(t,0);pf=np.maximum(tt-b,0)
        design=np.column_stack([np.ones(len(t)),t,t*t,pw,pw*pw,pf,pf*pf])
        co=np.linalg.lstsq(design,xy,rcond=None)[0];errors=np.linalg.norm(design@co-xy,axis=1)
        return float(errors@errors),co,errors
    gap=floor-wall;bounds=[(-.9,.9),(gap-.9,gap+.9)]
    seeds=[(a,gap+b) for a in (-.6,0,.6) for b in (-.6,0,.6)]
    start=min(seeds,key=lambda v:fit(v)[0])
    result=minimize(lambda v:fit(v)[0],start,method='Nelder-Mead',bounds=bounds,
                    options={'xatol':1e-7,'fatol':1e-8,'maxiter':300})
    if not result.success or abs(result.x[0])>.85 or abs(result.x[1]-gap)>.85:return None
    sse,co,errors=fit(result.x)
    if np.sqrt(sse/len(frames))>1.5*scale or errors.max()>3*scale:return None
    w,b=result.x/fps;t=tt-w;pw=np.maximum(t,0);pf=np.maximum(tt-b,0)
    base=np.column_stack([np.ones(len(t)),t,t*t])
    def residual(design):return float(np.sum((design@np.linalg.lstsq(design,xy,rcond=None)[0]-xy)**2))
    wall_only=residual(np.column_stack([base,pw,pw*pw]))
    floor_only=residual(np.column_stack([base,pf,pf*pf]))
    if wall_only<2*max(sse,scale*scale) or floor_only<4*max(sse,scale*scale):return None
    dt=b-w;wall_in=co[1];wall_out=co[1]+co[3]
    floor_in=wall_out+2*(co[2]+co[4])*dt;floor_out=floor_in+co[5]
    if (wall_in@inward>=-9.6*scale or wall_out@inward<96*scale
            or (wall_out-wall_in)@inward<192*scale
            or floor_in[1]<48*scale or floor_out[1]>-96*scale
            or floor_in[1]-floor_out[1]<192*scale
            or (co[2]+co[4])[1]<=0 or (co[2]+co[4]+co[6])[1]<=0):return None
    floor_point=co[0]+wall_out*dt+(co[2]+co[4])*dt*dt
    if np.linalg.norm(co[0]-points[wall])>8*scale or np.linalg.norm(floor_point-points[floor])>5*scale:return None
    return dict(wall_subframe=float(wall+result.x[0]),floor_subframe=float(wall+result.x[1]),
        wall_point=co[0].tolist(),floor_point=floor_point.tolist(),observed_frames=frames,
        rms_px=float(np.sqrt(sse/len(frames))),wall_only_sse_ratio=wall_only/max(sse,1e-9),
        floor_only_sse_ratio=floor_only/max(sse,1e-9),wall_incoming_normal_px_s=float(wall_in@inward),
        wall_outgoing_normal_px_s=float(wall_out@inward),floor_incoming_px_s=floor_in.tolist(),
        floor_outgoing_px_s=floor_out.tolist())


def retype_wall_floor_sequences(events, track, pframes, calibration, spec, stride=3, mapper=None):
    """Retype both contacts atomically, preserving timestamps except floor refinement.

    A hit followed by a weak wall hypothesis must support two distinct physical
    turns, four-player clearance at each, and stable three-branch image fits.
    Other contacts and observation boundaries are hard limits. No points are
    synthesized, and no contact is deleted or added.
    """
    points=track.get('points_raw') or track['points'];ok=track.get('accepted')
    if ok is None:return []
    fps=track['fps'];scale=track['width']/1920.;count=max(4,round(.08*fps));right=count+1
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    spans=observation_spans(bounded,len(points));ordered=sorted(events,key=lambda e:e['frame']);audit=[]
    for hit,second in zip(ordered,ordered[1:]):
        f,old=hit['frame'],second['frame'];confidence=second.get('confidence')
        if (hit['type']!='hit' or second['type']!='wall_bounce'
                or any(e.get('source','auto')!='auto' for e in (hit,second))
                or confidence is None or not np.isfinite(confidence) or confidence>.7
                or not 3<=old-f<=round(.3*fps)):continue
        search=range(max(f+4,old-max(2,round(.08*fps))),old+max(2,round(.08*fps))+1)
        lo,hi=f-count-1,max(search,default=old)+right
        if not any(a<=lo and hi<=b for a,b in spans):continue
        if any(e is not hit and e is not second and lo<=e['frame']<=hi for e in ordered):continue
        if not all(ok[j] and points[j] is not None and np.isfinite(points[j]).all() for j in range(lo,hi+1)):continue
        g=max(search,key=lambda j:points[j][1])
        if (points[g][1]<=max(points[g-1][1],points[g+1][1])+scale
                or points[g-1][1]-points[g-3][1]<=2*scale
                or points[g+3][1]-points[g+1][1]>=-2*scale):continue
        wall=side_wall_point(points[f],calibration,spec)
        if wall is None:continue
        ground=_ground_point(points[g],calibration)
        if ground is None or not (.15<ground[0]<spec.width-.15 and .15<ground[1]<spec.length-.15):continue
        clearance_wall=_clearance(points,f,pframes,stride,wall['point'],fps,.35)
        clearance_floor=_clearance(points,g,pframes,stride,ground,fps,.5)
        if clearance_wall is None or clearance_floor is None:continue
        inward=np.asarray(wall['inward_image'])
        if ((np.asarray(points[f-1])-points[f-count])@inward>=-2*scale
                or (np.asarray(points[g-1])-points[f+1])@inward<=2*scale):continue
        fits=[_joint_fit(points,f,g,n,right,fps,scale,inward) for n in (count,count+1)]
        if any(fit is None for fit in fits):continue
        if any(abs(fits[0][key]-fits[1][key])>.5 for key in ('wall_subframe','floor_subframe')):continue
        if any(np.linalg.norm(np.asarray(fits[0][key])-fits[1][key])>5*scale for key in ('wall_point','floor_point')):continue
        target=int(np.floor(np.mean([fit['floor_subframe'] for fit in fits])+.5))
        if target!=g or abs(np.mean([fit['wall_subframe'] for fit in fits])-f)>.75:continue
        before=[dict(hit),dict(second)]
        hit.update(type='wall_bounce',confidence=min(hit.get('confidence',.7),.7),
                   court_x=wall['point'][0],court_y=wall['point'][1])
        second.update(frame=g,type='floor_bounce',confidence=min(confidence,.7),
                      court_x=float(ground[0]),court_y=float(ground[1]))
        for e in (hit,second):e.pop('player',None);e.pop('player_id',None)
        audit.append(dict(frame=f,floor_frame=g,previous_events=before,wall=wall,ground_pose=ground.tolist(),
            ground_homography=mapper.to_court(np.asarray([points[g]]))[0].tolist() if mapper is not None else None,
            fits=fits,wall_clearance=clearance_wall,floor_clearance=clearance_floor,source='inferred',
            reason='joint_observed_side_wall_then_floor_turns'))
    events.sort(key=lambda e:e['frame'])
    return audit
