"""Experimental joint timing and wall checks around an occluded racket hit."""
import numpy as np
from scipy.optimize import minimize_scalar

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans
from courtlens.pipeline.wall_continuity import filter_smooth_wall_apexes


def _contact_fit(points, before, after, old, fps, scale):
    frames=before+after; xy=np.asarray([points[f] for f in frames])
    offsets=np.asarray(frames)-old
    def fit(c):
        ts=(offsets-c)/fps; post=np.maximum(ts,0)
        design=np.column_stack([np.ones(len(ts)),ts,post,post*post])
        coef=np.linalg.lstsq(design,xy,rcond=None)[0]
        errors=np.linalg.norm(design@coef-xy,axis=1)
        return float(errors@errors),coef,errors
    low,high=.25,after[0]-old-.25
    if high<=low:return None
    grid=np.linspace(low,high,max(5,round((high-low)*4)+1))
    i=int(np.argmin([fit(c)[0] for c in grid]))
    if i==0 or i==len(grid)-1:return None
    result=minimize_scalar(lambda c:fit(c)[0],bounds=(grid[i-1],grid[i+1]),method='bounded')
    if not result.success:return None
    sse,coef,errors=fit(result.x)
    contrast=min(fit(result.x-.5)[0],fit(result.x+.5)[0])-sse
    if (np.sqrt(sse/len(frames))>1.5*scale or errors.max()>3*scale or contrast<scale*scale
            or fit(0)[0]<4*max(sse,scale*scale)):return None
    vi,vo=coef[1],coef[1]+coef[2];ni,no=np.linalg.norm(vi),np.linalg.norm(vo)
    if min(ni,no)<192*scale:return None
    angle=float(np.degrees(np.arccos(np.clip(vi@vo/(ni*no),-1,1))))
    if angle<30:return None
    return dict(subframe=float(old+result.x),point=coef[0].tolist(),
                observed_frames=frames,rms_px=float(np.sqrt(sse/len(frames))),angle_degrees=angle)


def _smooth_departure_wall(event, points, outgoing, fps, scale):
    confidence=event.get('confidence')
    if (event['type']!='wall_bounce' or event.get('source','auto')!='auto'
            or confidence is None or not np.isfinite(confidence) or confidence>.7):return None
    f=event['frame'];left=[j for j in outgoing if j<=f];right=[j for j in outgoing if j>=f]
    if min(len(left),len(right))<3:return None
    ts=(np.asarray(outgoing)-f)/fps;xy=np.asarray([points[j] for j in outgoing])
    # A real shallow wall contact can fit a quadratic over five frames. Keep
    # a resolved reversal anywhere in this window even when the event timestamp
    # is off by a frame and total velocity remains similar. Apexes use the longer
    # separate continuity check, never this short monotonic-departure test.
    steps=np.diff(xy,axis=0)
    if any(axis.min() < -scale and axis.max() > scale for axis in steps.T):return None
    design=np.column_stack([np.ones(len(ts)),ts,ts*ts])
    errors=np.linalg.norm(design@np.linalg.lstsq(design,xy,rcond=None)[0]-xy,axis=1)
    def velocity(frames):
        t=(np.asarray(frames)-f)/fps
        d=np.column_stack([np.ones(len(t)),t,t*t])
        return np.linalg.lstsq(d,np.asarray([points[j] for j in frames]),rcond=None)[0][1]
    vi,vo=velocity(left),velocity(right);ni,no=np.linalg.norm(vi),np.linalg.norm(vo)
    jump=float(np.linalg.norm(vi-vo)/max(ni,no,1e-8))
    if (np.sqrt(np.mean(errors**2))>scale or errors.max()>2*scale
            or min(ni,no)<192*scale or vi@vo<=0 or jump>.25):return None
    return dict(frame=f,type='wall_bounce',action='suppressed',source='inferred',
                original_confidence=confidence,observed_frames=outgoing,
                rms_px=float(np.sqrt(np.mean(errors**2))),relative_velocity_jump=jump,
                reason='smooth_observed_departure_in_joint_contact_fit')


def refine_departure_contacts(events, track, pframes, stride=3, mapper=None):
    """Commit wall suppression only together with a stable, wrist-supported hit.

    Two incoming observations support a short linear approach; two overlapping
    four-observation outgoing windows support curved flight. Other contacts and
    identity boundaries remain hard limits, except weak wall hypotheses whose
    fully observed local motion independently supports continuity.
    """
    points=track.get('points_raw') or track['points'];ok=track.get('accepted')
    if ok is None:return events,[],[]
    fps=track['fps'];scale=track['width']/1920.
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    spans=observation_spans(bounded,len(points));hits=[];walls=[];removed=set()
    ordered=sorted(events,key=lambda e:e['frame'])
    for event in ordered:
        old=event['frame']
        if event['type']!='hit' or event.get('source','auto')!='auto':continue
        span=next(((a,b) for a,b in spans if a<=old-1 and old+3<=b),None)
        if span is None:continue
        a,b=span
        def real(f):return a<=f<=b and ok[f] and points[f] is not None
        if not real(old-1) or not real(old) or real(old+1) or real(old+2):continue
        first=old+3
        while first<=min(b,old+max(3,round(.24*fps))) and not real(first):first+=1
        if first>old+max(3,round(.24*fps)):continue
        outgoing=list(range(first,first+5));before=[old-1,old]
        if not all(real(f) for f in outgoing):continue
        # A third incoming observation, when available, must substantiate the
        # short linear approach rather than reveal an adjacent bounce or kink.
        if real(old-2) and np.linalg.norm(np.asarray(points[old-2])-(2*np.asarray(points[old-1])-points[old]))>3*scale:continue
        neighbors=[e for e in ordered if e is not event and old-1<=e['frame']<=outgoing[-1]]
        checked=[_smooth_departure_wall(e,points,outgoing,fps,scale) for e in neighbors]
        if any(row is None for row in checked):continue
        fits=[_contact_fit(points,before,outgoing[offset:offset+4],old,fps,scale) for offset in (0,1)]
        if (any(fit is None for fit in fits) or abs(fits[0]['subframe']-fits[1]['subframe'])>.5
                or np.linalg.norm(np.asarray(fits[0]['point'])-fits[1]['point'])>12*scale):continue
        target=int(np.floor(np.mean([fit['subframe'] for fit in fits])+.5))
        if not old<target<first:continue
        if any(e is not event and e not in neighbors and abs(e['frame']-target)<=2 for e in ordered):continue
        point=np.mean([fit['point'] for fit in fits],axis=0)
        players=[p for p in nearby_players(pframes,target,stride) if p.get('conf',0)>=.7 and p.get('pid')
                 and racket_distance(point,p) is not None and racket_distance(point,p)<=.3]
        if len(players)!=1:continue
        pid=players[0]['pid'];departure=[]
        for f in outgoing:
            p=next((p for p in nearby_players(pframes,f,stride) if p.get('pid')==pid and p.get('conf',0)>=.7),None)
            distance=racket_distance(points[f],p) if p is not None else None
            if distance is not None and distance>=.35:departure.append(f)
        if len(departure)<2:continue
        event['frame']=target;event.pop('court_x',None);event.pop('court_y',None)
        if mapper is not None:
            ground=mapper.to_court(point[None])[0];event.update(court_x=float(ground[0]),court_y=float(ground[1]))
        removed.update(id(e) for e in neighbors);walls.extend(checked)
        hits.append(dict(previous_frame=old,frame=target,gap_frames=[old+1,first-1],fits=fits,
            contact_image_px=point.tolist(),player_id=pid,departure_frames=departure,source='inferred',
            reason='stable_observed_departure_across_occluded_hit'))
        # The established outgoing flight can also test a later smooth image
        # apex, while preserving intervening contacts, identity limits and strong walls.
        end=min(b,target+round(.8*fps))
        next_contact=next((e['frame'] for e in ordered if e is not event and e['frame']>target
            and id(e) not in removed and e['type']!='wall_bounce'),None)
        if next_contact is not None:end=min(end,next_contact-1)
        candidates=[e for e in ordered if e['type']=='wall_bounce' and id(e) not in removed and first<=e['frame']<=end]
        # Test each candidate without borrowing through another surviving wall.
        for wall in candidates:
            lo=max(first,max((e['frame']+1 for e in candidates if e['frame']<wall['frame']),default=first))
            hi=min(end,min((e['frame']-1 for e in candidates if e['frame']>wall['frame']),default=end))
            local={**bounded,'segments':[[lo,hi]]} if lo<=hi else None
            if local is None:continue
            _,rejections=filter_smooth_wall_apexes([wall],local)
            if rejections:
                removed.add(id(wall));walls.extend(rejections)
    return sorted([e for e in events if id(e) not in removed],key=lambda e:e['frame']),hits,walls
