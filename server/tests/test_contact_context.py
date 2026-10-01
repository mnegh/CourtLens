import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.tracking import build_track
from courtlens.pipeline.contact_context import attribute_hits, recover_padel_serves
from courtlens.pipeline.events import drop_handling_touches
from courtlens.pipeline.rallies import segment
from courtlens.models_ml.event_classifier import EventClassifier


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_hit_evidence_rejects_smooth_arc_and_retains_impulse(fps):
    from courtlens.pipeline.contact_context import filter_hit_evidence
    f = round(fps)
    ts = (np.arange(3*f)-f)/fps
    smooth = np.column_stack([500+100*ts, 400+200*ts**2]).tolist()
    track = dict(points=smooth, points_raw=smooth, accepted=[True]*len(ts),
                 segments=[[0,len(ts)-1]], fps=fps, width=1920)
    event = dict(frame=f,type='hit')
    kept, audit = filter_hit_evidence([event],track)
    assert not kept and audit[0]['reason']=='smooth_observed_arc_without_contact_kink'
    impulse = np.column_stack([500+np.where(ts<0,100*ts,900*ts),
                               400+np.where(ts<0,-200*ts,700*ts)]).tolist()
    track['points_raw'] = impulse
    assert filter_hit_evidence([event],track)[0] == [event]


def test_hit_evidence_preserves_occluded_launch_and_protected_or_reviewed_events():
    from courtlens.pipeline.contact_context import filter_hit_evidence
    points = [[500+10*f,400] for f in range(50)]
    track = dict(points=points,accepted=[True]*50,segments=[[10,49]],fps=25,width=1920)
    event = dict(frame=10,type='hit')
    assert filter_hit_evidence([event],track)[0] == [event]  # no incoming side
    track['segments']=[[0,12]]
    kept, audit = filter_hit_evidence([event],track)
    assert kept == [event]
    assert audit[0]['reason']=='insufficient_observed_outgoing_flight'
    assert audit[0]['action']=='retained'
    assert filter_hit_evidence([event],track,{10})[0] == [event]
    reviewed={**event,'source':'manual'}
    assert filter_hit_evidence([reviewed],track)[0] == [reviewed]


def test_hit_evidence_does_not_count_filled_points_or_cross_identity_boundary():
    from courtlens.pipeline.contact_context import filter_hit_evidence
    points = [[500+10*f,400] for f in range(50)]
    track = dict(points=points,accepted=[True]*50,segments=[[0,12],[13,49]],fps=25,width=1920)
    event=dict(frame=10,type='hit')
    kept, audit = filter_hit_evidence([event],track)
    assert kept == [event] and audit[0]['outgoing_observations'] == 2
    track['segments']=[[0,49]];track['accepted'][12:15]=[False]*3
    kept, audit = filter_hit_evidence([event],track)
    assert kept == [event] and audit[0]['outgoing_observations'] == 1


def test_observed_nearby_terminal_contact_can_shorten_a_real_flight():
    from courtlens.pipeline.contact_context import filter_hit_evidence
    points = [[500+10*f,400] for f in range(50)]
    track = dict(points=points,accepted=[True]*50,segments=[[0,12]],fps=25,width=1920)
    events=[dict(frame=10,type='hit'),dict(frame=12,type='wall_bounce')]
    assert filter_hit_evidence(events,track)[0] == events


def test_visual_overhead_survives_two_missing_contact_observations():
    from courtlens.pipeline.contact_context import filter_hit_evidence
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_occluded_overhead.json').read_text())
    event = dict(frame=fixture['event_frame'], type='hit')
    kept, audit = filter_hit_evidence([event], fixture['track'])
    assert kept == [event]
    assert audit[0]['outgoing_observations'] == 2
    assert audit[0]['action'] == 'retained'


def test_amateur_service_drop_reacquires_ball_and_recovers_contact():
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_service_drop.json').read_text())
    points, segments, accepted, raw = build_track(fixture['candidates'], 1920, 25)
    start = fixture['source_start_frame']
    for frame, truth in [(15390, (1439,720.6)), (15391,(1432.7,732.7)), (15392,(1426.3,746.9))]:
        assert accepted[frame-start]
        assert np.linalg.norm(raw[frame-start]-truth) < 6
    assert accepted[15409-start] and accepted[15410-start]
    assert not any(s <= 15386-start and e >= 15390-start for s,e in segments)
    track = dict(points_raw=raw, accepted=accepted, segments=segments, fps=25, width=1920)
    players = {int(f):v for f,v in fixture['players'].items()}
    bounce = dict(frame=15397-start, type='floor_bounce')
    hits, context = recover_padel_serves([bounce], track, players, fixture['stride'],10,6.95)
    assert len(hits) == 1
    assert fixture['reference_hit'][0] <= hits[0]['frame'] <= fixture['reference_hit'][1]
    assert context[0]['source'] == 'inferred'
    assert not recover_padel_serves([bounce, hits[0]], track, players,3,10,6.95)[0]
    # A video edit cannot masquerade as an occluded service contact.
    track['break_frames'] = [15405-start]
    assert not recover_padel_serves([bounce], track, players,3,10,6.95)[0]


def test_classifier_features_do_not_cross_identity_switch():
    class InspectBooster:
        def __init__(self): self.windows = []
        def predict(self, features):
            self.windows.append(features)
            return np.tile([1.,0.,0.], (len(features),1))
    classifier = EventClassifier.__new__(EventClassifier)
    classifier.booster = InspectBooster()
    points = [[100+5*f,400] for f in range(20)] + [[1200+5*f,700] for f in range(20)]
    classifier.scan(points,[[0,19],[20,39]],1920,30)
    second_start = classifier.booster.windows[1][0]
    assert np.isnan(second_start[:15]).all()  # incoming side is unobserved
    assert np.nanmax(np.abs(second_start[:30])) < .01  # no 1000px jump


def test_known_cut_splits_tracking_and_rally_margins():
    detections = [[100+8*f,400,1.] for f in range(60)]
    points, spans, _, _ = build_track(detections,1920,30,break_frames=[30])
    assert spans == [[0,29],[30,59]]
    rows = segment([list(p) for p in points],
        [dict(frame=28,type='hit'),dict(frame=32,type='hit')],30,break_frames=[30])
    assert len(rows) == 2
    assert rows[0]['end_frame'] < 30 <= rows[1]['start_frame']


def test_player_attribution_uses_racket_reach_not_airborne_ground_projection():
    event = dict(frame=10,type='hit',court_x=5,court_y=18)
    wrists = [[0,0,0]]*9+[[510,310,1],[530,310,1]]
    player = dict(pid='near',box=[480,250,550,450],feet_court=[5,2],kps=wrists)
    attribute_hits([event], [[520,300]]*20,{10:[player]},3,10)
    assert event['player'] == 'near' and event['player_id'] == 'near'


def test_two_local_touches_do_not_create_rally_but_unknown_launch_survives():
    points = [[300.+f%3,700.] for f in range(200)]
    events = [dict(frame=f,type='hit',player_id='a') for f in (20,40)]
    kept, count = drop_handling_touches(events,points,1920,25,[True]*200)
    assert count == 2 and not kept
    mask = [True]*41+[False]*159
    kept, count = drop_handling_touches(events,points,1920,25,mask)
    assert [e['frame'] for e in kept] == [40]
    # Missing observations between apparent same-player hits cannot establish handling.
    mask = [False]*200
    kept, _ = drop_handling_touches(events,points,1920,25,mask)
    assert kept == events


def test_rally_excludes_feed_and_does_not_start_from_lone_bounce():
    points = [[100,500]]*100
    assert segment(points,[dict(frame=10,type='floor_bounce')],25) == []
    evs = [dict(frame=10,type='hit'),dict(frame=25,type='floor_bounce'),dict(frame=35,type='hit')]
    rows = segment(points,evs,25,serve_frames=[35],feed_frames=[25])
    assert len(rows) == 2 and rows[1]['start_frame'] == 35


def test_amateur_overhead_recovers_visible_ball_and_resolves_bounce_typing():
    from courtlens.pipeline.contact_context import resolve_racket_bounces
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_overhead.json').read_text())
    _, spans, accepted, raw = build_track(fixture['candidates'],1920,25)
    offset = fixture['source_start_frame']
    assert accepted[10906-offset]  # previously an interpolated frame
    assert np.linalg.norm(raw[10907-offset]-[980.3,395.4]) < 6
    frame = 10905-offset
    event = dict(frame=frame,type='floor_bounce',confidence=.95)
    track = dict(points_raw=raw,accepted=accepted,segments=spans,fps=25)
    players = {int(f):p for f,p in fixture['players'].items()}
    changes = resolve_racket_bounces([event],track,players,3)
    assert event['type'] == 'hit' and event['confidence'] <= .7
    assert changes[0]['source'] == 'inferred'
    # Player pose alone cannot invent contact through unobserved ball motion.
    event['type'] = 'floor_bounce';track['accepted'] = [False]*len(raw)
    assert not resolve_racket_bounces([event],track,players,3)
    assert event['type'] == 'floor_bounce'


def test_observed_overhead_or_service_launch_breaks_handling_chain():
    points = [[300.+f%3,700.] for f in range(200)]
    events = [dict(frame=f,type='hit',player_id='a') for f in (20,40,60)]
    kept, _ = drop_handling_touches(events,points,1920,25,[True]*200,{40})
    assert kept == events
