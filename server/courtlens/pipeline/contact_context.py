"""Player and launch evidence for contact attribution and padel service context.

These are conservative inferred events, not visual-reference labels. A missing
contact can be proposed only after an observed service-drop bounce and an
observed outgoing flight; its uncertainty interval stays in the audit artifact.
"""
import numpy as np


def filter_hit_evidence(events, track, protected_frames=(), *, candidates=None,
                        corroboration_only=False):
    """Reject automatic hit hypotheses unsupported by the observed ball motion.

    One-sided support is allowed for an occluded incoming serve. Missing
    outgoing observations are audited, never sufficient for rejection: a real
    strike can briefly hide the ball. A fully observed, very smooth local arc
    does not substantiate an impulsive racket contact.
    These are conservative image-evidence checks, not measured 3D acceleration.
    Optional raw candidates may corroborate exactly one missing observation;
    all original smoothness thresholds still apply. ``corroboration_only``
    runs just that additional check after contextual classification, avoiding
    a second pass over the original fully observed rejection rule.
    """
    from courtlens.pipeline.trajectory import observation_spans

    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None:
        return events, []
    fps = track['fps']; scale = track['width']/1920.
    spans = observation_spans(track, len(points))
    cuts = track.get('break_frames', [])
    ordered = sorted(events, key=lambda e: e['frame'])
    kept, audit = [], []
    for index, event in enumerate(ordered):
        f = event['frame']
        if (event['type'] != 'hit' or f in protected_frames
                or event.get('source', 'auto') != 'auto'):
            kept.append(event); continue
        span = next(((a,b) for a,b in spans if a <= f <= b), None)
        if span is None:
            kept.append(event); continue  # a separately recovered hidden launch
        a, b = span
        prev = ordered[index-1]['frame'] if index else a-1
        nxt = ordered[index+1]['frame'] if index+1 < len(ordered) else b+1
        outgoing = [g for g in range(f+1, min(b, f+int(np.ceil(.16*fps)), nxt)+1)
                    if accepted[g] and points[g] is not None]
        reason = None
        # A nearby terminal contact can legitimately shorten the outgoing arc.
        terminal_observed = (nxt <= b and index+1 < len(ordered)
                             and ordered[index+1]['type'] in ('floor_bounce','wall_bounce','net_contact')
                             and nxt in outgoing)
        if len(outgoing) < 3 and not terminal_observed:
            reason = 'insufficient_observed_outgoing_flight'
        radius = max(2, round(.12*fps))
        window = list(range(max(a, f-radius, prev+1), min(b, f+radius, nxt-1)+1))
        frames = [g for g in window
                  if accepted[g] and points[g] is not None]
        corroborated = None
        missing = [g for g in window if g not in frames]
        # A single detector observation can corroborate an otherwise smooth
        # arc. It never becomes an accepted track point or a speed input.
        # Keep the contact itself observed, require both sides, and forbid
        # borrowing across another contact, a cut or an identity boundary.
        if (reason is None and candidates is not None and len(missing) == 1
                and missing[0] != f and f in frames and len(frames) >= 6
                and sum(g < f for g in frames) >= 2
                and sum(g > f for g in frames) >= 2
                and not any(window[0] < cut <= window[-1] for cut in cuts)):
            g = missing[0]
            t0 = (np.asarray(frames)-f)/fps
            design0 = np.column_stack([np.ones(len(t0)), t0, t0*t0])
            xy0 = np.asarray([points[j] for j in frames])
            coef = np.linalg.lstsq(design0, xy0, rcond=None)[0]
            errors0 = np.linalg.norm(xy0-design0@coef, axis=1)
            tg = (g-f)/fps
            predicted = np.array([1., tg, tg*tg])@coef
            nearby = [c for c in candidates[g] if len(c) >= 3
                      and c[2] >= .8 and np.all(np.isfinite(c[:3]))
                      and np.linalg.norm(np.asarray(c[:2])-predicted) <= 4.*scale] if g < len(candidates) else []
            if (len(nearby) == 1 and np.sqrt(np.mean(errors0**2)) <= 1.5*scale
                    and errors0.max() <= 3.*scale):
                corroborated = (g, nearby[0])
                frames = sorted(frames+[g])
        if corroboration_only and corroborated is None:
            kept.append(event); continue
        left = [g for g in frames if g < f]; right = [g for g in frames if g > f]
        rms = maximum = None
        if (reason is None and len(left) >= 3 and len(right) >= 3
                and (f-left[0])/fps >= .06 and (right[-1]-f)/fps >= .06
                and not any(left[0] < cut <= right[-1] for cut in cuts)):
            t = (np.asarray(frames)-f)/fps
            xy = np.asarray([corroborated[1][:2] if corroborated and g == corroborated[0]
                             else points[g] for g in frames])
            design = np.column_stack([np.ones(len(t)), t, t*t])
            fit = design@np.linalg.lstsq(design, xy, rcond=None)[0]
            errors = np.linalg.norm(xy-fit, axis=1)
            rms, maximum = float(np.sqrt(np.mean(errors**2))), float(errors.max())
            if rms <= 1.5*scale and maximum <= 3.*scale:
                reason = 'smooth_observed_arc_without_contact_kink'
        if reason:
            suppress = reason == 'smooth_observed_arc_without_contact_kink'
            audit.append(dict(frame=f, type='hit', reason=reason,
                action='suppressed' if suppress else 'retained',
                outgoing_observations=len(outgoing), smooth_fit_rms_px=rms,
                smooth_fit_max_px=maximum, source='inferred'))
            if corroborated is not None:
                audit[-1]['raw_corroboration'] = dict(frame=corroborated[0],
                    xy=corroborated[1][:2], confidence=corroborated[1][2])
        if reason != 'smooth_observed_arc_without_contact_kink':
            kept.append(event)
    return kept, audit


def nearby_players(pframes, frame, stride):
    for offset in sorted(range(-stride, stride + 1), key=abs):
        players = pframes.get(frame + offset)
        if players:
            return players
    return []


def filter_unreachable_hits(events, track, pframes, protected_frames=()):
    """Reject an observed hit location far from all four tracked padel players.

    Complete, confident wrist coverage is required in several nearby poses.
    A missing player or hidden contact is uncertainty, not evidence of absence.
    Image-space reach is deliberately generous and is not a 3D distance test.
    """
    from courtlens.pipeline.trajectory import observation_spans

    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None or not pframes:
        return events, []
    fps = track['fps']; radius = max(2,round(.16*fps)); age = max(1,round(.12*fps))
    spans = observation_spans(track,len(points))

    def complete(players):
        if len(players) != 4 or len({p.get('pid') for p in players if p.get('pid')}) != 4:
            return False
        return all(p['box'][3] > p['box'][1] and len(p.get('kps',[])) >= 11
                   and all(k[2] >= .7 for k in p['kps'][9:11]) for p in players)

    full = {g:ps for g,ps in pframes.items() if complete(ps)}
    kept, audit = [], []
    for event in events:
        f = event['frame']
        if (event['type'] != 'hit' or event.get('source','auto') != 'auto'
                or f in protected_frames or not accepted[f] or points[f] is None):
            kept.append(event); continue
        span = next(((a,b) for a,b in spans if a <= f <= b),None)
        if span is None:
            kept.append(event); continue
        frames = [g for g in range(max(span[0],f-radius),min(span[1],f+radius)+1)
                  if accepted[g] and points[g] is not None]
        if len(frames) < 5 or sum(g < f for g in frames) < 2 or sum(g > f for g in frames) < 2:
            kept.append(event); continue
        distances, poses, identities = [], [], None
        for g in frames:
            candidates = [j for j in range(max(span[0],g-age),min(span[1],g+age)+1) if j in full]
            if not candidates:
                break
            pose = min(candidates,key=lambda j:(abs(j-g),j))
            players = full[pose];ids = {p['pid'] for p in players}
            if identities is not None and identities != ids:
                break
            identities = ids
            distance = min(float(np.linalg.norm(np.asarray(points[g])-k[:2]))/(p['box'][3]-p['box'][1])
                           for p in players for k in p['kps'][9:11])
            if distance <= .9:
                break
            # A closer partial pose can show a player reaching the ball. It
            # must not be overridden by an older/future complete snapshot.
            ambiguous = False
            for j in range(max(span[0],g-age),min(span[1],g+age)+1):
                if abs(j-g) > abs(pose-g):
                    continue
                for player in pframes.get(j,[]):
                    d = racket_distance(points[g],player)
                    x1,y1,x2,y2 = player['box'];h = max(1.,y2-y1)
                    if ((d is not None and d <= .9) or
                            (d is None and x1-h <= points[g][0] <= x2+h
                             and y1-h <= points[g][1] <= y2+h)):
                        ambiguous = True
            if ambiguous:
                break
            poses.append(pose);distances.append(distance)
        if len(distances) == len(frames) and len(set(poses)) >= 2:
            audit.append(dict(frame=f,type='hit',action='suppressed',source='inferred',
                reason='observed_ball_outside_all_four_players_racket_reach',
                observed_frames=frames,pose_frames=poses,player_ids=sorted(identities),
                nearest_wrist_body_heights=distances))
        else:
            kept.append(event)
    return kept, audit


def filter_wrist_holds(events, track, pframes, stride, protected_frames=()):
    """Reject hits while observed ball positions remain beside the same wrist.

    A single close wrist is compatible with a stroke. Sustained proximity on
    both sides of the candidate instead supports catching/carrying the ball.
    This does not identify the racket hand or declare the whole interval dead.
    Missing observations cannot establish a hold; identity/cut limits apply.
    """
    from courtlens.pipeline.trajectory import observation_spans

    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None or not pframes:
        return events, []
    fps = track['fps']
    spans = observation_spans(track, len(points))
    radius = max(1, round(.28*fps))
    pose_age = max(1, round(.04*fps))
    max_gap = max(2, round(.16*fps))
    offsets = sorted(range(-min(stride,pose_age), min(stride,pose_age)+1), key=abs)
    kept, audit = [], []
    for event in events:
        f = event['frame']
        if (event['type'] != 'hit' or event.get('source', 'auto') != 'auto'
                or f in protected_frames):
            kept.append(event); continue
        span = next(((a,b) for a,b in spans if a <= f <= b), None)
        if span is None:
            kept.append(event); continue
        rows = {}
        observed = []
        for g in range(max(span[0], f-radius), min(span[1], f+radius)+1):
            if not accepted[g] or points[g] is None:
                continue
            observed.append(g)
            pose = next((g+df for df in offsets if pframes.get(g+df)), None)
            if pose is None:
                continue
            for player in pframes[pose]:
                pid = player.get('pid')
                height = player['box'][3]-player['box'][1]
                if not pid or height <= 0:
                    continue
                keypoints = player.get('kps', [])
                for wrist in (9,10):
                    if len(keypoints) <= wrist or keypoints[wrist][2] < .7:
                        continue
                    distance = float(np.linalg.norm(np.asarray(points[g])-keypoints[wrist][:2])/height)
                    rows.setdefault((pid,wrist), []).append((g,distance,pose))
        evidence = None
        for (pid,wrist), observations in rows.items():
            by_frame = {row[0]: row for row in observations}
            # A visible ball with no usable wrist pose cannot bridge two
            # apparent holds. Only short ball occlusions may remain unobserved.
            observations = [by_frame.get(g, (g,float('inf'),-1)) for g in observed]
            run = []
            for row in observations + [(-1,float('inf'),-1)]:
                if row[1] > .10 or (run and row[0]-run[-1][0] > max_gap):
                    if (len(run) >= 6 and run[-1][0]-run[0][0] >= radius
                            and len(run) >= .6*(run[-1][0]-run[0][0]+1)
                            and sum(g < f for g,_,_ in run) >= 2
                            and sum(g > f for g,_,_ in run) >= 2
                            and len({pose for _,_,pose in run}) >= 3):
                        evidence = dict(frame=f, type='hit', player_id=pid,
                            wrist_index=wrist, observed_frames=[g for g,_,_ in run],
                            pose_frames=sorted({pose for _,_,pose in run}),
                            wrist_distances_body_heights=[d for _,d,_ in run],
                            reason='sustained_observed_ball_at_wrist',
                            action='suppressed', source='inferred')
                        break
                    run = []
                if row[1] <= .10:
                    run.append(row)
            if evidence is not None:
                break
        if evidence is None:
            kept.append(event)
        else:
            audit.append(evidence)
    return kept, audit


def resolve_floor_hits(events, track, pframes, stride, mapper, spec):
    """Retype a local downward/upward reversal away from visible rackets.

    This is contextual evidence, not a monocular measurement of ball height.
    The ground projection only rules out impossible floor locations. Missing
    player or ball observations cannot establish a floor contact.
    """
    from courtlens.pipeline.trajectory import observation_spans

    if mapper is None or track.get('accepted') is None:
        return []
    points = track.get('points_raw') or track['points']
    accepted = track['accepted']; fps = track['fps']; scale = track['width']/1920.
    spans = observation_spans(track, len(points))
    changes = []
    for event in events:
        f = event['frame']
        if event['type'] != 'hit' or event.get('source', 'auto') != 'auto':
            continue
        span = next(((a,b) for a,b in spans if a <= f <= b), None)
        if span is None:
            continue
        a,b = span
        radius = max(1, round(.04*fps))
        for c in sorted(range(max(a,f-radius), min(b,f+radius)+1), key=lambda g: abs(g-f)):
            # Directly observed neighbors establish the reversal. Longer fits
            # can mistake a later association jump for the outgoing velocity.
            step = max(1, round(.04*fps))
            frames = [c-2*step,c-step,c,c+step]
            if (frames[0] < a or frames[-1] > b
                    or not all(accepted[g] and points[g] is not None for g in frames)):
                continue
            xy = np.asarray([points[g] for g in frames])
            incoming = xy[2]-xy[0]; outgoing = xy[3]-xy[2]
            if outgoing[1] > -3*scale:
                later = c+2*step
                if (later <= b and all(accepted[g] and points[g] is not None
                                      for g in range(c+step,later+1))):
                    frames[-1] = later
                    xy[-1] = points[later]
                    outgoing = xy[3]-xy[2]
            if incoming[1] < 5*scale or outgoing[1] > -3*scale:
                continue
            if xy[1,1] > xy[2,1]+scale or xy[1,1] < xy[0,1]-scale:
                continue
            # A horizontal reversal of more than localization noise contradicts
            # the ordinary floor-bounce hypothesis.
            if incoming[0]*outgoing[0] < 0 and min(abs(incoming[0]),abs(outgoing[0])) > 2*scale:
                continue
            # Don't overwrite a neighbouring contact's type or timing.
            if any(other is not event and abs(other['frame']-c) <= radius for other in events):
                continue
            point = xy[2]
            players = nearby_players(pframes, c, stride)
            if len(players) < 3:
                continue
            distances = []
            ambiguous = False
            for player in players:
                x1,y1,x2,y2 = player['box']; height = max(1.,y2-y1)
                distance = racket_distance(point, player)
                # Absent wrists close to a player are uncertainty, not proof
                # that their racket cannot reach the ball.
                if distance is None:
                    if x1-.5*height <= point[0] <= x2+.5*height and y1-.4*height <= point[1] <= y2+.2*height:
                        ambiguous = True
                        break
                else:
                    distances.append(distance)
            if ambiguous or len(distances) < 3 or min(distances) <= .5:
                continue
            if not mapper.on_ground(point[None])[0]:
                continue
            ground = mapper.to_court(point[None])[0]
            if not (.5 < ground[0] < spec.width-.5 and .5 < ground[1] < spec.length-.5):
                continue
            changes.append(dict(frame=c, previous_frame=f, from_type='hit',to_type='floor_bounce',
                reason='observed_vertical_reversal_away_from_rackets', source='inferred',
                observed_frames=frames, nearest_wrist_body_heights=float(min(distances))))
            event.update(frame=c, type='floor_bounce', confidence=min(event.get('confidence',.6),.65),
                         court_x=float(ground[0]),court_y=float(ground[1]))
            event.pop('player',None);event.pop('player_id',None)
            break
    return changes


def recover_suppressed_floors(events, candidates, track, pframes, stride, mapper, spec):
    """Restore suppressed classifier peaks only after observed floor evidence.

    The classifier's temporal maximum suppression cannot distinguish two
    physical contacts by itself. Reuse the same calibrated, wrist-separated
    floor test as retyping; a probability peak alone never creates an event.
    Existing events are immutable obstacles, including manual contacts.
    """
    from courtlens.pipeline.trajectory import observation_spans

    recovered, audit = [], []
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted')
    if accepted is None or mapper is None or not pframes:
        return recovered, audit
    spans = observation_spans(track, len(points))
    radius = max(1, round(.04*track['fps']))
    for candidate in sorted(candidates, key=lambda e: (-e['confidence'], e['frame'])):
        if (candidate['type'] not in ('hit', 'floor_bounce')
                or candidate.get('source', 'auto') != 'auto'):
            continue
        if any(abs(e['frame']-candidate['frame']) <= radius for e in events+recovered):
            continue
        proposal = dict(candidate, type='hit')
        # resolve_floor_hits only mutates automatic hits. Mark neighboring
        # copies as manual to use their locations without retyping them.
        neighbours = [dict(e, source='manual') for e in events+recovered]
        changes = resolve_floor_hits(neighbours+[proposal], track, pframes, stride, mapper, spec)
        if not changes:
            continue
        # Recovery needs a clear observed excursion on both sides. Tiny local
        # extrema can be detector jitter on a rolling or stationary ball.
        f = proposal['frame']
        bounds = next((b for b in spans if b[0] <= f <= b[1]), None)
        reach = max(3, round(.12*track['fps']))
        if bounds is None or f-reach < bounds[0] or f+reach > bounds[1]:
            continue
        support = list(range(f-reach, f+reach+1))
        if not all(accepted[g] and points[g] is not None for g in support):
            continue
        scale = track['width']/1920.
        center = np.asarray(points[f])
        if min(center[1]-points[f-reach][1], center[1]-points[f+reach][1]) < 12*scale:
            continue
        # A jump to a net marking and back can also make a vertical minimum.
        # Both sides must form coherent short paths, not step-like switches.
        # Curvature from gravity and perspective is valid on each side. Four
        # or more observations constrain a quadratic without fitting every
        # point exactly, while abrupt association switches remain incoherent.
        time = np.arange(reach+1)
        design = np.column_stack([np.ones(reach+1), time, time*time])
        residuals = []
        for lo, hi in [(f-reach, f), (f, f+reach)]:
            xy = np.asarray(points[lo:hi+1])
            fitted = design@np.linalg.lstsq(design, xy, rcond=None)[0]
            residuals.append(float(np.sqrt(np.mean(np.sum((fitted-xy)**2, axis=1)))))
        if max(residuals) > 5*scale:
            continue
        # A colored shoe can mimic a bouncing ball. A candidate close to an
        # ankle is ambiguous, even when the wrists are far away. A real bounce
        # next to a foot is left to ordinary detection rather than recovered.
        near_foot = False
        for g in support:
            for player in nearby_players(pframes, g, stride):
                height = player['box'][3]-player['box'][1]
                if height <= 0:
                    continue
                ankles = [k for k in player.get('kps', [])[15:17] if k[2] >= .5]
                if any(np.linalg.norm(np.asarray(points[g])-k[:2])/height <= .15 for k in ankles):
                    near_foot = True
        if near_foot:
            continue
        recovered.append(proposal)
        audit.append(dict(changes[0], classifier_type=candidate['type'],
                          classifier_confidence=candidate['confidence'],
                          excursion_support_frames=support,
                          side_fit_rms_px=residuals,
                          reason='suppressed_classifier_peak_with_observed_floor_evidence'))
    return recovered, audit


def racket_distance(point, player):
    """Distance to a visible wrist, in body heights (racket reach included)."""
    box = player['box']
    height = max(1., box[3] - box[1])
    wrists = [k[:2] for k in player.get('kps', [])[9:11] if k[2] >= .5]
    if not wrists:
        return None
    return min(float(np.linalg.norm(np.asarray(point) - w)) / height for w in wrists)


def attribute_hits(events, points, pframes, stride, net_y):
    """Use image-space racket reach, avoiding airborne-ball ground parallax."""
    for event in events:
        if event['type'] != 'hit':
            continue
        f = event['frame']
        if not 0 <= f < len(points) or points[f] is None:
            continue
        ranked = []
        for player in nearby_players(pframes, f, stride):
            if not player.get('feet_court'):
                continue
            distance = racket_distance(points[f], player)
            if distance is not None and distance <= .6:
                ranked.append((distance, player))
        ranked.sort(key=lambda item: item[0])
        # Leave ambiguous attribution empty instead of creating same-player
        # handling chains from an arbitrary nearest ground-plane projection.
        if not ranked or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .1):
            continue
        player = ranked[0][1]
        event['player'] = 'near' if player['feet_court'][1] < net_y else 'far'
        event['player_id'] = player.get('pid')


def resolve_racket_bounces(events, track, pframes, stride):
    """Resolve a bounce-like reversal beside an elevated visible wrist.

    Image-space floor/hit kinematics alone are ambiguous. Require observed
    motion on both sides, close racket reach and the upper half of the body.
    Keep confidence modest because the player pose is also an estimate.
    """
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted', [False]*len(points))
    changes = []
    window = max(2, round(.12*track['fps']))
    for event in events:
        f = event['frame']
        if event['type'] != 'floor_bounce' or points[f] is None:
            continue
        span = next(((s,e) for s,e in track['segments'] if s <= f <= e), None)
        if span is None:
            continue
        before = sum(accepted[g] for g in range(max(span[0],f-window),f))
        after = sum(accepted[g] for g in range(f+1,min(span[1]+1,f+window+1)))
        if min(before,after) < 2:
            continue
        for player in nearby_players(pframes,f,stride):
            box = player['box']; height = box[3]-box[1]
            d = racket_distance(points[f],player)
            if d is not None and d < .18 and box[1]-.1*height <= points[f][1] < box[1]+.45*height:
                changes.append(dict(frame=f,from_type='floor_bounce',to_type='hit',
                    reason='observed_reversal_at_elevated_wrist',source='inferred'))
                event['type'] = 'hit'
                event['confidence'] = min(event.get('confidence',.6),.7)
                break
    return changes


def recover_padel_serves(events, track, pframes, stride, net_y, serve_depth):
    """Return proposed hits plus a temporal context audit; never join ball tracks."""
    points = track.get('points_raw') or track['points']
    accepted = track.get('accepted', [False] * len(points))
    fps, width = track['fps'], track['width']
    proposals, contexts = [], []
    for bounce in events:
        if bounce['type'] != 'floor_bounce':
            continue
        b = bounce['frame']
        pre = [f for f in range(max(0, b-round(.2*fps)), b+1)
               if points[f] is not None and accepted[f]]
        if len(pre) < 4 or points[b] is None:
            continue
        # A dropped ball descends mostly vertically in the image. A fast
        # incoming return is not service preparation.
        delta = np.asarray(points[pre[-1]]) - points[pre[0]]
        if delta[1] < width*.015 or abs(delta[0]) > .6*delta[1]:
            continue
        incoming = float(np.linalg.norm(delta)) / ((pre[-1]-pre[0])/fps)
        for start, end in track['segments']:
            if not b + .12*fps <= start <= b + .8*fps:
                continue
            if any(b < f <= start for f in track.get('break_frames', [])):
                continue
            out = [f for f in range(start, min(end+1, start+max(4, round(.16*fps))))
                   if points[f] is not None and accepted[f]]
            if len(out) < 4:
                continue
            ts = (np.asarray(out) - start) / fps
            xy = np.asarray([points[f] for f in out])
            coef = np.polyfit(ts, xy, 2)
            speed = np.linalg.norm(coef[1])
            if speed < max(width*.35, 1.8*incoming):
                continue
            candidates = []
            for f in range(max(b+1, start-round(.12*fps)), start+1):
                point = np.polyval(coef, (f-start)/fps)
                for player in nearby_players(pframes, f, stride):
                    feet = player.get('feet_court')
                    if not feet or abs(feet[1]-net_y) < serve_depth-1.:
                        continue
                    box = player['box']; height = max(1., box[3]-box[1])
                    # Drop and subsequent strike must belong to this player.
                    if not (box[0]-.4*height <= points[b][0] <= box[2]+.4*height
                            and box[1] <= points[b][1] <= box[3]+.15*height):
                        continue
                    distance = racket_distance(point, player)
                    if distance is not None and distance <= .25:
                        candidates.append((distance, f, player))
            if not candidates:
                continue
            _, frame, player = min(candidates, key=lambda row: row[0])
            # An existing hit owns this contact; do not produce a duplicate.
            if any(e['type'] == 'hit' and abs(e['frame']-frame) <= .16*fps
                   for e in events+proposals):
                continue
            hit = dict(frame=frame, type='hit', confidence=.55,
                       player='near' if player['feet_court'][1] < net_y else 'far',
                       player_id=player.get('pid'))
            proposals.append(hit)
            contexts.append(dict(frame=frame, feed_bounce_frame=b,
                start_frame=max(b+1, frame-1), end_frame=min(start, frame+1),
                reason='service_drop_then_occluded_launch', source='inferred',
                observed_launch_frames=out))
            break
    return proposals, contexts
