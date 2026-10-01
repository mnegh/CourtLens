"""Optional camera refinement using reviewed points on known floor lines."""
from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from courtlens.court.calibrate import (
    calibrate, mirror_labels, _project_pose, pose_is_sane, radial_model_covers_image,
)


def refine_with_lines(spec, image_points, image_size, lines, initial=None):
    """Return (calibration, audit), leaving the original unchanged on abstention.

    Each line supplies start_key/end_key, points_px and tolerance_px. Samples
    constrain membership of a known court line; their unknown positions along
    that line are fitted, never assigned metric coordinates by annotation.
    The principal point and aspect ratio stay fixed at the initial solution.
    """
    initial=initial or calibrate(spec,image_points,image_size)
    def abstain(reason):return initial,dict(status='abstained',reason=reason)
    lines=[line for line in lines if line.get('status','accepted')=='accepted']
    if not lines:return abstain('no_lines')
    if initial.camera_matrix is None:return abstain('no_initial_pose')
    points=mirror_labels(spec,image_points) if initial.flipped else dict(image_points)
    keys=[k for k in points if k not in initial.dropped_points]
    obj=np.asarray([spec.keypoints[k].xyz for k in keys],float)
    observed=np.asarray([points[k] for k in keys],float)
    width,height=image_size;scale=width/1920.
    starts=[];ends=[];line_pixels=[];tolerances=[];groups=[]
    for line in lines:
        a,b=(np.asarray(spec.keypoints[line[k]].xyz,float) for k in ('start_key','end_key'))
        xy=np.asarray(line['points_px'],float);tolerance=float(line['tolerance_px'])
        if (a[2]!=0 or b[2]!=0 or np.linalg.norm(a-b)<1e-6 or xy.ndim!=2 or xy.shape[1]!=2
                or len(xy)<6 or not np.isfinite(xy).all() or not np.isfinite(tolerance) or tolerance<=0
                or np.any(xy<0) or np.any(xy[:,0]>=width) or np.any(xy[:,1]>=height)):
            raise ValueError('invalid floor-line observations')
        if np.linalg.norm(np.ptp(xy,axis=0))<.4*width:return abstain('insufficient_line_span')
        if initial.flipped:
            a=a.copy();b=b.copy();a[1]=spec.length-a[1];b[1]=spec.length-b[1]
        starts.extend([a]*len(xy));ends.extend([b]*len(xy));line_pixels.extend(xy)
        tolerances.extend([tolerance]*len(xy));groups.append((len(line_pixels)-len(xy),len(line_pixels)))
    starts=np.asarray(starts);directions=np.asarray(ends)-starts;line_pixels=np.asarray(line_pixels)
    tolerances=np.asarray(tolerances);k0=np.asarray(initial.camera_matrix,float)
    ratio=k0[1,1]/k0[0,0];d0=np.asarray(initial.dist_coeffs,float)
    grid=np.linspace(0,1,301);fractions=[]
    for lo,hi in groups:
        projected,_=_project_pose(starts[lo]+grid[:,None]*directions[lo],k0,
            np.asarray(initial.rvec),np.asarray(initial.tvec),d0)
        fractions.extend(grid[np.argmin(np.linalg.norm(projected[None]-line_pixels[lo:hi,None],axis=2),axis=1)])
    initial_vector=np.r_[np.log(k0[0,0]),initial.rvec,initial.tvec,d0[:2],fractions]
    def unpack(v):
        k=k0.copy();k[0,0]=np.exp(v[0]);k[1,1]=k[0,0]*ratio
        return k,np.r_[v[7:9],0.,0.,0.],v[1:4],v[4:7]
    def residual(v):
        k,d,r,t=unpack(v)
        world=np.concatenate([obj,starts+v[9:,None]*directions])
        uv=cv2.projectPoints(world,r,t,k,d)[0].reshape(-1,2)
        return np.r_[((uv[:len(keys)]-observed)/(4*scale)).ravel(),
                     ((uv[len(keys):]-line_pixels)/tolerances[:,None]).ravel()]
    # Distortion bounds limit the search, but the radial-coverage check below
    # remains necessary: coefficients within these bounds can still fold.
    lower=np.r_[np.log(.15*width),[-np.inf]*6,[-1.,-1.],[0.]*len(line_pixels)]
    upper=np.r_[np.log(6*width),[np.inf]*6,[1.,1.],[1.]*len(line_pixels)]
    if np.any(initial_vector<lower) or np.any(initial_vector>upper):return abstain('initial_pose_outside_search')
    result=least_squares(residual,initial_vector,bounds=(lower,upper),max_nfev=500,
                         xtol=1e-10,ftol=1e-10,gtol=1e-10)
    if not result.success or not np.isfinite(result.x).all():return abstain('fit_failed')
    k,d,r,t=unpack(result.x)
    if not radial_model_covers_image(k,d,image_size):return abstain('radial_fold')
    projected,front=_project_pose(obj,k,r,t,d)
    point_errors=np.linalg.norm(projected-observed,axis=1);point_rms=float(np.sqrt(np.mean(point_errors**2)))
    line_projected,line_front=_project_pose(starts+result.x[9:,None]*directions,k,r,t,d)
    line_errors=np.linalg.norm(line_projected-line_pixels,axis=1)
    if not front.all() or not line_front.all():return abstain('behind_camera')
    if point_rms>max(initial.pose_reproj_error_px*1.25,initial.pose_reproj_error_px+scale):return abstain('landmark_regression')
    if np.max(line_errors/tolerances)>2 or np.sqrt(np.mean((line_errors/tolerances)**2))>1:return abstain('line_residual')
    rotation=cv2.Rodrigues(r)[0];camera=(-rotation.T@t).tolist()
    # One camera model defines both floor and elevated geometry. This is the
    # undistorted image homography induced by z=0, not a separate plane fit.
    h_ic=k@np.column_stack([rotation[:,:2],t]);h_ci=np.linalg.inv(h_ic)
    all_keys=list(points);all_obj=np.asarray([spec.keypoints[key].xyz for key in all_keys],float)
    all_uv,_=_project_pose(all_obj,k,r,t,d)
    errors={key:float(np.linalg.norm(all_uv[i]-points[key])) for i,key in enumerate(all_keys)}
    overlay=[]
    for a,b in spec.lines:
        uv,front=_project_pose(np.linspace(a,b,12),k,r,t,d)
        if front.all():overlay.append(dict(points=uv.tolist(),elevated=a[2]!=0 or b[2]!=0))
    candidate=replace(initial,camera_matrix=k.tolist(),dist_coeffs=d.tolist(),rvec=r.tolist(),tvec=t.tolist(),
        camera_position=camera,pose_reproj_error_px=point_rms,point_errors_px=errors,
        h_court_from_image=h_ci.tolist(),h_image_from_court=h_ic.tolist(),overlay_lines=overlay)
    if not pose_is_sane(candidate,spec):return abstain('implausible_camera')
    return candidate,dict(status='refined',reason='reviewed_floor_line_constraints',
        point_rms_before=initial.pose_reproj_error_px,point_rms_after=point_rms,
        line_rms_px=float(np.sqrt(np.mean(line_errors**2))),line_max_px=float(line_errors.max()),
        samples=len(line_pixels),line_fractions=result.x[9:].tolist(),
        note='Fitted fractions are inferred locations on the line, not annotated world positions. Principal point and aspect ratio fixed. Floor mapping is induced by the refined pose.')
