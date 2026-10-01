"""Experimental floor contacts that retain downward image motion after impact."""
import numpy as np
from courtlens.pipeline.contact_context import nearby_players, racket_distance
from courtlens.pipeline.trajectory import observation_spans


def recover_perspective_floors(events, track, pframes, stride, mapper, spec):
    """Find a sharp observed slowdown after a hit, away from rackets and walls.

    A ball approaching the camera can keep moving down the image after bouncing.
    Require two coherent observed branches and an abrupt speed loss; smooth drag,
    missing detections, footwear proximity and boundary crossings cannot qualify.
    The ground mapping excludes impossible locations, but does not measure height.
    """
    if mapper is None or track.get('accepted') is None:return [],[]
    points=track.get('points_raw') or track['points'];ok=track['accepted']
    fps=track['fps'];scale=track['width']/1920.;radius=max(3,round(.12*fps))
    bounded={**track,'break_frames':track.get('break_frames',[])+track.get('identity_break_frames',[])}
    spans=observation_spans(bounded,len(points));found=[];audit=[]
    for first,last in spans:
        for frame in range(first+radius,last-radius+1):
            if any(abs(e['frame']-frame)<=radius for e in events+found):continue
            previous=[e for e in events+found if first<=e['frame']<frame]
            if not previous:continue
            prior=max(previous,key=lambda e:e['frame'])
            if prior['type']!='hit' or frame-prior['frame']>.8*fps:continue
            fs=list(range(frame-radius,frame+radius+1))
            if not all(ok[g] and points[g] is not None for g in fs):continue
            xy=np.asarray([points[g] for g in fs]);incoming=xy[radius]-xy[radius-1];outgoing=xy[radius+1]-xy[radius]
            if (incoming[1]<20*scale or outgoing[1]<=0 or outgoing[1]>.35*incoming[1]
                    or abs(incoming[0])>.5*incoming[1]):continue
            times=(np.asarray(fs)-frame)/fps;pos=np.maximum(times,0)
            design=np.column_stack([np.ones(len(fs)),times,times*times,pos,pos*pos])
            coef=np.linalg.lstsq(design,xy,rcond=None)[0];errors=np.linalg.norm(design@coef-xy,axis=1)
            vi,vo=coef[1],coef[1]+coef[3];ni,no=np.linalg.norm(vi),np.linalg.norm(vo)
            if (np.sqrt(np.mean(errors**2))>3*scale or errors.max()>6*scale
                    or vi[1]<=0 or vo[1]<=0 or ni<track['width']*.3
                    or no>.35*ni or np.linalg.norm(coef[0]-points[frame])>4*scale):continue
            smooth=design[:,:3];smooth_error=float(np.sum((smooth@np.linalg.lstsq(smooth,xy,rcond=None)[0]-xy)**2))
            if smooth_error<8*max(float(errors@errors),scale*scale):continue
            point=np.asarray(points[frame]);ground=mapper.to_court(point[None])[0]
            if not mapper.on_ground(point[None])[0] or not (.75<ground[0]<spec.width-.75 and .75<ground[1]<spec.length-.75):continue
            clear=True;distances=[]
            for g in fs:
                players=nearby_players(pframes,g,stride)
                if len(players)!=4 or len({p.get('pid') for p in players if p.get('pid')})!=4:
                    clear=False;break
                for p in players:
                    h=p['box'][3]-p['box'][1];d=racket_distance(points[g],p)
                    if h<=0 or p.get('conf',0)<.7 or d is None or d<=.7:
                        clear=False;break
                    ankles=[k for k in p.get('kps',[])[15:17] if k[2]>=.5]
                    if abs(g-frame)<=max(1,round(.04*fps)):
                        if any(np.linalg.norm(np.asarray(points[g])-k[:2])/h<=.25 for k in ankles):
                            clear=False;break
                        # Cropped feet far from the contact do not make it a
                        # shoe. Missing ankle evidence near the body does.
                        x1,y1,x2,y2=p['box'];x,y=points[g]
                        if not ankles and x1-.3*h<=x<=x2+.3*h and y>=y2-.4*h:
                            clear=False;break
                    distances.append(d)
                if not clear:break
            if not clear:continue
            event=dict(frame=frame,type='floor_bounce',confidence=.55,court_x=float(ground[0]),court_y=float(ground[1]))
            found.append(event)
            audit.append(dict(frame=frame,preceding_hit=prior['frame'],observed_frames=fs,
                incoming_speed_px_s=float(ni),outgoing_speed_px_s=float(no),
                fit_rms_px=float(np.sqrt(np.mean(errors**2))),smooth_to_contact_sse=smooth_error/max(float(errors@errors),1e-9),
                nearest_wrist_body_heights=float(min(distances)),source='inferred',
                reason='observed_downward_deceleration_inside_court_after_hit'))
    return found,audit
