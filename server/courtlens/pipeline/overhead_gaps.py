"""Experimental contact recovery across short overhead observation gaps."""
import numpy as np

from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def recover_overhead_gaps(events, track, pframes, stride=3):
    """Replace local bounce hypotheses with a supported, occluded overhead hit.

    Local incoming/outgoing lines must meet inside the short observation gap,
    beside a raised wrist, with a substantial downward acceleration and sustained
    departure. The gap is the timing uncertainty interval; its fitted timestamp
    is not physical ground truth. No fitted ball point enters the track.
    """
    points=track.get('points_raw') or track['points']; accepted=track.get('accepted')
    if accepted is None: return events, []
    fps=track['fps']; scale=track['width']/1920.; audit=[]; result=list(events)
    count=max(3,round(.12*fps)); radius=max(count+1,round(.24*fps))
    bounded_track={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    for first,last in observation_spans(bounded_track,len(points)):
        f=first
        while f<=last:
            if accepted[f] and points[f] is not None:
                f+=1;continue
            left=f
            while f<=last and not (accepted[f] and points[f] is not None):f+=1
            right=f-1
            if left==first or f>last or right-left+1>max(2,round(.12*fps)):continue
            before=[g for g in range(max(first,left-radius),left) if accepted[g] and points[g] is not None][-count:]
            after=[g for g in range(right+1,min(last,right+radius)+1) if accepted[g] and points[g] is not None][:count]
            if min(len(before),len(after))<count:continue
            middle=(left+right)/2
            fits=[]
            for frames in (before,after):
                t=(np.asarray(frames)-middle)/fps;xy=np.asarray([points[g] for g in frames])
                design=np.column_stack([np.ones(len(t)),t]);coef=np.linalg.lstsq(design,xy,rcond=None)[0]
                rms=float(np.sqrt(np.mean(np.sum((design@coef-xy)**2,axis=1))))
                fits.append((coef,rms))
            (inc,ir),(out,orr)=fits
            ni,no=np.linalg.norm(inc[1]),np.linalg.norm(out[1])
            if (max(ir,orr)>3*scale or inc[1,1]<=0 or out[1,1]<=0
                    or no<max(.3*track['width'],2.5*ni)
                    or abs(out[1,0])>out[1,1]):continue
            delta=out[1]-inc[1]
            time=-float((out[0]-inc[0])@delta)/float(delta@delta)
            contact=middle+fps*time
            if not left<=contact<=right:continue
            a=inc[0]+inc[1]*time;b=out[0]+out[1]*time
            if np.linalg.norm(a-b)>12*scale:continue
            point=(a+b)/2;frame=int(np.floor(contact+.5))
            players=[]
            for player in nearby_players(pframes,frame,stride):
                h=player['box'][3]-player['box'][1]
                if player.get('conf',0)<.7 or not player.get('pid') or h<=0:continue
                raised=[k for k in player.get('kps',[])[9:11] if k[2]>=.8
                        and k[1]<player['box'][1]-.1*h]
                distance=min((np.linalg.norm(point-k[:2])/h for k in raised),default=10.)
                if distance<=.25 and point[1]<player['box'][1]:players.append((distance,player))
            if len(players)!=1:continue
            distance,player=players[0]
            departure=[]
            for g in range(right+1,min(last,right+round(.28*fps))+1):
                if not accepted[g] or points[g] is None:continue
                same=[p for p in nearby_players(pframes,g,stride) if p.get('pid')==player['pid'] and p.get('conf',0)>=.7]
                if len(same)!=1:continue
                d=racket_distance(points[g],same[0])
                if d is not None and d>=.5:departure.append(g)
            if len(departure)<3:continue
            separation=max(2,round(.08*fps))
            # The fitted timestamp lies inside an unobserved interval. Measure
            # ownership from that whole interval, rather than its rounded fit;
            # otherwise a one-frame geometric retiming can strand a false wall
            # inside the incoming fit and prevent the identical image evidence
            # from recovering the hit. Only weak bounce hypotheses may enter
            # the extra fringe; reviewed or confident contacts still block it.
            owned=[e for e in result if left-separation<=e['frame']<=right+separation]
            if not owned or any(e['type'] not in ('wall_bounce','floor_bounce')
                    or e.get('source','auto')!='auto' for e in owned):continue
            fringe=[e for e in owned if abs(e['frame']-frame)>separation]
            if any(e.get('confidence') is None or not np.isfinite(e['confidence'])
                    or e['confidence']>.7 for e in fringe):continue
            if any(before[0]<=e['frame']<=after[-1]
                   and all(e is not old for old in owned) for e in result):continue
            result=[e for e in result if all(e is not old for old in owned)]
            event=dict(frame=frame,type='hit',confidence=.55,player_id=player['pid'])
            result.append(event)
            audit.append(dict(frame=frame,gap_frames=[left,right],subframe=contact,
                contact_image_px=point.tolist(),player_id=player['pid'],source='inferred',
                reason='raised_wrist_and_accelerating_departure_across_gap',
                observed_before=before,observed_after=after,departure_frames=departure,
                incoming_fit_rms_px=ir,outgoing_fit_rms_px=orr,
                incoming_speed_px_s=float(ni),outgoing_speed_px_s=float(no),
                wrist_distance=float(distance),replaced=[dict(e) for e in owned]))
    return sorted(result,key=lambda e:e['frame']),audit
