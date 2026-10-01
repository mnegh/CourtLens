"""Local contact timing from genuine observations around a short tracking gap."""
import numpy as np
from scipy.optimize import minimize_scalar


def refine_occluded_contact(points, accepted, frame, fps, width, bounds,
                            lo=None, hi=None):
    """Return (frame, audit), refining only a supported, occluded velocity change.

    Two quadratic image paths share their contact position, but can change
    velocity and acceleration. This models local projection curvature without
    interpolated points or a claimed 3D trajectory. Identity and neighbouring
    contact bounds are hard limits. An ambiguous fit leaves the original alone.
    """
    if accepted is None or bounds is None:
        return frame, None
    a,b = bounds
    if not a <= frame <= b:
        return frame,None
    def real(f):
        return a <= f <= b and accepted[f] and points[f] is not None
    radius=max(1,round(.08*fps))
    missing=[g for g in range(max(a,frame-radius),min(b,frame+radius)+1) if not real(g)]
    if not missing:
        return frame,None
    middle=min(missing,key=lambda g:abs(g-frame))
    left=right=middle
    while left>a and not real(left-1):left-=1
    while right<b and not real(right+1):right+=1
    # Existing kink refinement already localizes contacts inside a gap well.
    # Curved extrapolation is for detections stuck on an observed gap edge;
    # do not trade a plausible hidden timestamp for model-dependent precision.
    if left <= frame <= right:
        return frame,None
    if left==a or right==b or right-left+1 > max(2,round(.16*fps)):
        return frame,None
    count=max(5,round(.2*fps))
    before=list(range(left-count,left));after=list(range(right+1,right+count+1))
    if not all(real(g) for g in before+after):
        return frame,None
    frames=np.asarray(before+after)
    xy=np.asarray([points[g] for g in frames],float)
    # Seconds keep derivatives comparable across frame rates.
    def fit(c):
        t=(frames-c)/fps;positive=np.maximum(t,0)
        design=np.column_stack([np.ones(len(t)),t,t*t,positive,positive*positive])
        coef=np.linalg.lstsq(design,xy,rcond=None)[0]
        error=np.linalg.norm(design@coef-xy,axis=1)
        return float(error@error),coef,error
    low,high=left-1,right+1
    grid=np.linspace(low,high,2*(high-low)+1)
    costs=np.asarray([fit(c)[0] for c in grid]);i=int(np.argmin(costs))
    if i==0 or i==len(grid)-1:
        return frame,None
    opt=minimize_scalar(lambda c:fit(c)[0],bounds=(grid[i-1],grid[i+1]),method='bounded')
    if not opt.success:
        return frame,None
    c=float(opt.x);sse,coef,errors=fit(c)
    if not left-.25 <= c <= right+.25:
        return frame,None
    scale=width/1920.
    if np.sqrt(sse/len(frames))>3*scale or errors.max()>6*scale:
        return frame,None
    t=(frames-c)/fps
    smooth=np.column_stack([np.ones(len(t)),t,t*t])
    smooth_sse=float(np.sum((smooth@np.linalg.lstsq(smooth,xy,rcond=None)[0]-xy)**2))
    if smooth_sse<4*max(sse,scale*scale):
        return frame,None
    incoming=coef[1];outgoing=coef[1]+coef[3]
    ni,no=np.linalg.norm(incoming),np.linalg.norm(outgoing)
    if min(ni,no)<1e-6:
        return frame,None
    angle=float(np.degrees(np.arccos(np.clip(incoming@outgoing/(ni*no),-1,1))))
    if angle<20 and max(ni,no)<1.6*min(ni,no):
        return frame,None
    # Flat minima do not provide subframe timing evidence. A half-frame shift
    # must worsen the total fit by at least one scaled squared pixel.
    contrast=min(fit(c-.5)[0],fit(c+.5)[0])-sse
    if contrast<scale*scale:
        return frame,None
    result=int(round(c))
    if result < (lo if lo is not None else a) or result > (hi if hi is not None else b):
        return frame,None
    if result==frame or fit(frame)[0]<1.2*max(sse,scale*scale):
        return frame,None
    return result,dict(frame=result,previous_frame=frame,subframe=c,
        contact_image_px=coef[0].tolist(),
        gap_frames=[left,right],observed_frames=frames.tolist(),
        rms_px=float(np.sqrt(sse/len(frames))),max_error_px=float(errors.max()),
        smooth_to_contact_sse_ratio=smooth_sse/max(sse,1e-9),
        velocity_angle_degrees=angle,source='inferred',
        reason='continuous_curved_paths_across_observation_gap')
