"""Experimental floor evidence bounded by a following racket contact."""
import numpy as np
from scipy.optimize import minimize_scalar
from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def recover_pre_hit_floors(events,track,pframes,stride,mapper,spec):
    """Recover an observed downward slowdown before the ball reaches a racket.

    Fit contact time between adjacent observations. A nearby later hit supplies
    the approach context; its support is excluded from the floor fit. No fitted
    location becomes a ball observation or a physical-speed measurement.
    """
    if mapper is None or track.get('accepted') is None:return [],[]
    pts=track.get('points_raw') or track['points'];ok=track['accepted'];fps=track['fps']
    scale=track['width']/1920.;radius=max(4,round(.12*fps));found=[];audit=[]
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    for first,last in observation_spans(bounded,len(pts)):
        for split in range(first+radius,last-2):
            previous=[e for e in events+found if e['frame']<split]
            following=[e for e in events if split<=e['frame']<=last]
            if not following:continue
            hit=min(following,key=lambda e:e['frame']);hf=hit['frame']
            if hit['type']!='hit' or not max(4,round(.08*fps))<=hf-split<=round(.3*fps):continue
            lo=max(first,split-radius,max((e['frame']+1 for e in previous),default=first))
            hi=min(last,split+radius-1,hf-max(2,round(.06*fps)))
            if split-lo<4 or hi-split+1<4:continue
            frames=list(range(lo,hi+1))
            if not all(ok[f] and pts[f] is not None for f in frames):continue
            incoming=np.asarray(pts[split-1])-pts[split-2];step=np.asarray(pts[split])-pts[split-1]
            if incoming[1]<10*scale or step[1]<0 or step[1]>.65*incoming[1]:continue
            xy=np.asarray([pts[f] for f in frames]);offset=np.asarray(frames)-split
            def fit(c):
                t=(offset-c)/fps;pos=np.maximum(t,0)
                design=np.column_stack([np.ones(len(t)),t,t*t,pos,pos*pos])
                coef=np.linalg.lstsq(design,xy,rcond=None)[0]
                errors=np.linalg.norm(design@coef-xy,axis=1)
                return float(errors@errors),coef,errors
            opt=minimize_scalar(lambda c:fit(c)[0],bounds=(-1.,0.),method='bounded')
            if not opt.success or not -.95<opt.x<-.05:continue
            sse,coef,errors=fit(opt.x);vi,vo=coef[1],coef[1]+coef[3]
            if (np.sqrt(sse/len(frames))>2*scale or errors.max()>4*scale
                    or vi[1]<track['width']*.3 or not 0<=vo[1]<.35*vi[1]
                    or abs(vo[0]-vi[0])>.35*vi[1]
                    or min(fit(opt.x-.25)[0],fit(opt.x+.25)[0])-sse<scale*scale):continue
            point=coef[0];ground=mapper.to_court(point[None])[0]
            if not mapper.on_ground(point[None])[0] or not (.75<ground[0]<spec.width-.75 and .75<ground[1]<spec.length-.75):continue
            frame=int(np.floor(split+opt.x+.5))
            if any(abs(e['frame']-frame)<=max(2,round(.04*fps)) for e in events+found):continue
            players=nearby_players(pframes,frame,stride)
            if len(players)<3:continue
            clear=True;distances=[]
            for p in players:
                h=p['box'][3]-p['box'][1];d=racket_distance(point,p)
                if h<=0 or p.get('conf',0)<.7 or d is None or d<=.35:
                    clear=False;break
                ankles=[k for k in p.get('kps',[])[15:17] if k[2]>=.5]
                if any(np.linalg.norm(point-k[:2])/h<=.25 for k in ankles):clear=False;break
                x1,y1,x2,y2=p['box']
                if not ankles and x1-.3*h<=point[0]<=x2+.3*h and point[1]>=y2-.4*h:clear=False;break
                distances.append((d,p))
            if not clear:continue
            # The ball approaches the same identified player's racket later.
            candidates=[]
            for d,p in distances:
                if not p.get('pid'):continue
                approach=[]
                for g in range(max(split,hf-round(.04*fps)),min(last,hf+round(.04*fps))+1):
                    if not ok[g] or pts[g] is None:continue
                    same=[q for q in nearby_players(pframes,g,stride) if q.get('pid')==p['pid'] and q.get('conf',0)>=.7]
                    if len(same)==1:
                        distance=racket_distance(pts[g],same[0])
                        if distance is not None:approach.append((g,distance))
                if approach:
                    g,close=min(approach,key=lambda v:v[1])
                    if close<=.3 and d-close>=.2:candidates.append((p['pid'],d,g,close))
            if len(candidates)!=1:continue
            pid,d,g,close=candidates[0]
            found.append(dict(frame=frame,type='floor_bounce',confidence=.55,court_x=float(ground[0]),court_y=float(ground[1])))
            audit.append(dict(frame=frame,subframe=float(split+opt.x),interval=[split-1,split],following_hit=hf,
                contact_image_px=point.tolist(),observed_frames=frames,player_id=pid,
                floor_wrist_distance=float(d),approach_frame=g,approach_wrist_distance=float(close),
                fit_rms_px=float(np.sqrt(sse/len(frames))),source='inferred',
                reason='observed_floor_slowdown_before_racket_approach'))
    return found,audit
