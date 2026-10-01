"""Experimental stable timing of observed hits following a floor contact."""
import numpy as np
from scipy.optimize import minimize_scalar
from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def _fit_contact(points,frames,old,fps,width,low,high):
    xy=np.asarray([points[f] for f in frames]);offset=np.asarray(frames)-old
    def fit(c):
        t=(offset-c)/fps;pos=np.maximum(t,0)
        design=np.column_stack([np.ones(len(t)),t,t*t,pos,pos*pos])
        coef=np.linalg.lstsq(design,xy,rcond=None)[0]
        errors=np.linalg.norm(design@coef-xy,axis=1)
        return float(errors@errors),coef,errors
    grid=np.linspace(low,high,2*(high-low)+1);costs=[fit(c)[0] for c in grid];i=int(np.argmin(costs))
    if i==0 or i==len(grid)-1:return None
    opt=minimize_scalar(lambda c:fit(c)[0],bounds=(grid[i-1],grid[i+1]),method='bounded')
    if not opt.success:return None
    sse,coef,errors=fit(opt.x);scale=width/1920.
    if (np.sqrt(sse/len(frames))>2*scale or errors.max()>4*scale
            or fit(0)[0]<4*max(sse,scale*scale)
            or min(fit(opt.x-.5)[0],fit(opt.x+.5)[0])-sse<scale*scale):return None
    vi,vo=coef[1],coef[1]+coef[3];ni,no=np.linalg.norm(vi),np.linalg.norm(vo)
    if ni<width*.03 or no<width*.1:return None
    angle=float(np.degrees(np.arccos(np.clip(vi@vo/(ni*no),-1,1))))
    if angle<30 and max(ni,no)<2.5*min(ni,no):return None
    return dict(subframe=float(old+opt.x),point=coef[0].tolist(),rms_px=float(np.sqrt(sse/len(frames))),angle_degrees=angle,observed_frames=frames)


def refine_hits_after_floor(events,track,pframes,stride=3,mapper=None):
    """Retime only surviving automatic hits when two observation windows agree.

    Four genuine observations per side are required in each fit. The immediate
    contact corridor is excluded, since a detector may follow an overlapping
    racket. Fits never alter ball observations; disagreement preserves timing.
    """
    points=track.get('points_raw') or track['points'];ok=track.get('accepted')
    if ok is None:return []
    fps=track['fps'];gap=max(1,round(.04*fps));shift=max(2,round(.06*fps))
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    spans=observation_spans(bounded,len(points));audit=[]
    ordered=sorted(events,key=lambda e:e['frame']);frames=[e['frame'] for e in ordered]
    for index,event in enumerate(ordered):
        old=frames[index]
        if event['type']!='hit' or event.get('source','auto')!='auto' or index==0:continue
        previous=ordered[index-1]
        if previous['type']!='floor_bounce' or old-frames[index-1]>.3*fps:continue
        span=next(((a,b) for a,b in spans if a<=old<=b),None)
        if span is None:continue
        lo=max(span[0],frames[index-1]+1);hi=min(span[1],frames[index+1]-1 if index+1<len(frames) else span[1])
        estimates=[]
        for delta in (0,-1):
            before=list(range(old-gap-3+delta,old-gap+1+delta))
            after=list(range(old+gap+delta,old+gap+4+delta))
            support=before+after
            if support[0]<lo or support[-1]>hi or not all(ok[f] and points[f] is not None for f in support):break
            low=max(-shift,before[-1]-old);high=min(shift,after[0]-old)
            if high-low<2:break
            fit=_fit_contact(points,support,old,fps,track['width'],low,high)
            if fit is None:break
            estimates.append(fit)
        if len(estimates)!=2 or abs(estimates[0]['subframe']-estimates[1]['subframe'])>.5:continue
        target=int(np.floor(np.mean([r['subframe'] for r in estimates])+.5))
        if target==old or any(e is not event and abs(e['frame']-target)<=2 for e in events):continue
        point=np.mean([r['point'] for r in estimates],axis=0)
        if np.linalg.norm(np.asarray(estimates[0]['point'])-estimates[1]['point'])>12*track['width']/1920.:continue
        players=[p for p in nearby_players(pframes,target,stride) if p.get('conf',0)>=.7
                 and p.get('pid') and racket_distance(point,p) is not None and racket_distance(point,p)<=.3]
        if len(players)!=1:continue
        event['frame']=target;event.pop('court_x',None);event.pop('court_y',None)
        if mapper is not None:
            ground=mapper.to_court(point[None])[0];event.update(court_x=float(ground[0]),court_y=float(ground[1]))
        audit.append(dict(frame=target,previous_frame=old,preceding_floor=frames[index-1],fits=estimates,
            contact_image_px=point.tolist(),player_id=players[0]['pid'],source='inferred',
            reason='two_bounded_contact_fits_agree_after_floor'))
    events.sort(key=lambda e:e['frame'])
    return audit
