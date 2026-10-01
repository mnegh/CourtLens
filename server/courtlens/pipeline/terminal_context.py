"""Experimental contextual inputs for rally-ending diagnostics; no DB writes."""
import numpy as np


def resolve_net_hit_conflicts(events, visual_audit, fps):
    """Replace only automatic hits contradicted by localized net-motion evidence.

    The upstream cue already requires observed near-net ball support and
    separation from rackets at onset. Preserve every non-auto record and all
    other event kinds. This resolver is used only by the isolated evaluator.
    """
    result=list(events);changes=[]
    for row in visual_audit:
        if row.get('reason')!='existing_event_at_onset':
            continue
        frame=row['frame']
        nearby=[e for e in result if abs(e['frame']-frame)<=round(.12*fps)]
        if not nearby or any(e.get('source')!='auto' or e['type']!='hit' for e in nearby):
            continue
        replacement=dict(frame=frame,type='net_contact',confidence=.55,source='auto')
        result=[e for e in result if e not in nearby]+[replacement]
        changes.append(dict(frame=frame,removed=nearby,added=replacement,
            reason='localized_net_deformation_separated_from_rackets'))
    return sorted(result,key=lambda e:(e['frame'],e['type'])),changes


def terminal_event_bridges(track, events, terminal_frames, serve_frames=()):
    """Bridge short missing-event gaps only immediately before terminal contacts.

    Observed positions, never interpolation, must cover most of the gap with
    no long loss and substantial motion. This is not a general play-state rule.
    """
    fps=float(track['fps']);points=track['points_raw'];accepted=track['accepted']
    scale=track['width']/1920.;bridges=[];audit=[]
    boundaries=set(track.get('break_frames',[]))|set(serve_frames)
    for left,right in zip(events,events[1:]):
        a,b=left['frame'],right['frame']
        if not 2*fps < b-a <= 3*fps:
            continue
        following=min((f for f in terminal_frames if f>=b),default=None)
        if following is None or following-a > 4*fps:
            continue
        if any(a<f<=following for f in boundaries):
            continue
        if a<0 or b>=len(points):
            continue
        fs=[f for f in range(a,b+1) if accepted[f] and points[f] is not None]
        if len(fs)<.6*(b-a+1):
            continue
        longest=max(y-x for x,y in zip([a]+fs,fs+[b]))
        xy=np.asarray([points[f] for f in fs],float)
        if not np.isfinite(xy).all() or longest > .32*fps:
            continue
        extent=float(np.linalg.norm(np.ptp(xy,axis=0)))
        if extent < 50*scale:
            continue
        bridges.append((a,b));audit.append(dict(first_event=a,last_event=b,
            terminal_frame=following,observed_fraction=len(fs)/(b-a+1),
            longest_observation_gap_frames=longest,extent_px=extent,
            reason='observed_activity_before_terminal_contact'))
    return bridges,audit
