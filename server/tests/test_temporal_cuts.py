"""Temporal edits require geometric and independent source-pixel evidence."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.cuts import pose_cut_proposals, refine_cut_frames
from courtlens.pipeline import tracking


def poses():
    before = [dict(box=[x,20,x+12,40],conf=.95,pid=str(i)) for i,x in enumerate([40,100,160,220])]
    after = deepcopy(before)
    for p in after[:2]:
        p['box'][1] += 130
        p['box'][3] += 130
    return dict(stride=3, frames={'0':before,'3':deepcopy(before),'6':after,'9':deepcopy(after)})


def image_support(mode='edit'):
    # Spatial changes occupy less than half the image, leaving a static court.
    rng = np.random.default_rng(42)
    base = rng.integers(25,55,(270,480,3),dtype=np.uint8)
    new = base.copy()
    new[40:150,40:160] += 100
    frames = []
    for f in range(13):
        if mode == 'edit': frame = base if f<6 else new
        elif mode == 'flicker': frame = base if f<6 else base+100
        elif mode == 'two_edits': frame = new if f==6 else base
        elif mode == 'continuous':
            frame = base.copy()
            frame[60:100,40+f*3:60+f*3] = 180
        else: raise ValueError(mode)
        frames.append(frame.copy())
    proposal = dict(first=4,last=7,boxes_before=[[40,40,160,150]],boxes_after=[[40,40,160,150]])
    return frames, proposal


def test_pose_proposal_ignores_identity_swaps_and_preserves_inputs():
    players = poses()
    original = deepcopy(players)
    proposals = pose_cut_proposals(players,25)
    assert [(p['first'],p['last']) for p in proposals] == [(3,6)]
    assert players == original
    # Identical geometry with completely changed/reordered IDs is not an edit.
    for f in ['6','9']:
        players['frames'][f] = deepcopy(players['frames']['0'][::-1])
        for p in players['frames'][f]:p['pid'] = 'changed'
    assert pose_cut_proposals(players,25) == []


@pytest.mark.parametrize('change', ['one_jump','missing_players','low_confidence','long_gap','unstable_before','low_rate'])
def test_insufficient_pose_evidence_abstains(change):
    players = poses()
    if change=='one_jump':
        for f in ['6','9']:players['frames'][f][1] = deepcopy(players['frames']['0'][1])
    if change=='missing_players':players['frames']['6'] = players['frames']['6'][:2]
    if change=='low_confidence':
        for p in players['frames']['6'][:2]:p['conf'] = .2
    if change=='long_gap':players['frames']['12'] = players['frames'].pop('9')
    if change=='unstable_before':
        for p in players['frames']['0']:p['box'][0]+=50;p['box'][2]+=50
    fps = 10 if change=='low_rate' else 25
    assert pose_cut_proposals(players,fps) == []


def test_source_pixels_find_first_frame_after_edit():
    frames, proposal = image_support()
    result = refine_cut_frames(frames,0,proposal,480,270)
    assert result['accepted'] and result['frame'] == 6
    assert result['ratio'] >= 3
    assert all(np.array_equal(a,b) for a,b in zip(frames,image_support()[0]))


@pytest.mark.parametrize('mode', ['flicker','two_edits','continuous'])
def test_pose_jump_without_unique_pixel_edit_is_rejected(mode):
    frames, proposal = image_support(mode)
    assert not refine_cut_frames(frames,0,proposal,480,270)['accepted']


def test_pixel_discontinuity_outside_pose_bracket_is_not_shifted_inside():
    frames, proposal = image_support()
    proposal.update(first=7,last=10)
    assert not refine_cut_frames(frames,0,proposal,480,270)['accepted']


def test_pixel_refinement_requires_baseline_context():
    frames, proposal = image_support()
    assert not refine_cut_frames(frames[4:8],4,proposal,480,270)['accepted']


def test_tracking_persists_detected_and_existing_cuts_without_mutating_sources(tmp_path,monkeypatch):
    from courtlens.pipeline import cuts
    raw = dict(fps=25,width=480,height=270,detections=[None]*15,break_frames=[4])
    (tmp_path/'ball_raw.json').write_text(json.dumps(raw))
    (tmp_path/'players.json').write_text(json.dumps(poses()))
    (tmp_path/'video.mp4').touch()
    monkeypatch.setattr(tracking,'clip_dir',lambda _:tmp_path)
    monkeypatch.setattr(tracking,'play_area_mask',lambda *args:None)
    monkeypatch.setattr(cuts,'detect_temporal_cuts',lambda *args:([8],[dict(frame=8,accepted=True)]))
    tracking.run('clip',lambda _:None)
    result = json.loads((tmp_path/'track.json').read_text())
    assert result['break_frames'] == [4,8]
    assert result['cut_detection']['status'] == 'evaluated'
    assert json.loads((tmp_path/'ball_raw.json').read_text()) == raw


def test_cut_splits_tracking_identity_even_with_continuous_ball_coordinates():
    candidates = [[[100+8*f,100,.99]] for f in range(40)]
    _, segments, _, _ = tracking.build_track(candidates,1920,25,[20])
    assert any(last<20 for first,last in segments)
    assert any(first>=20 for first,last in segments)
    assert all(not first<20<=last for first,last in segments)


def test_cut_created_rally_does_not_invent_serve_without_launch_evidence():
    from courtlens.pipeline.rallies import segment, serve_hits
    points = [[100+f,200] for f in range(100)]
    events = [dict(frame=f,type='hit',court_y=1) for f in [10,20,30,45,55,65]]
    rallies = segment(points,events,25,break_frames=[40])
    assert len(rallies) == 2
    assert rallies[1]['start_from_cut']
    assert serve_hits(rallies,events,10,6) == {10}
    assert serve_hits(rallies,events,10,6,[45]) == {10,45}


def test_confirmed_serve_boundary_takes_precedence_over_cut_split():
    from courtlens.pipeline.rallies import segment, serve_hits
    points = [[100+f,200] for f in range(100)]
    events = [dict(frame=f,type='hit',court_y=1) for f in [10,20,30,45,55,65]]
    rallies = segment(points,events,25,break_frames=[40],serve_frames=[45])
    assert not rallies[1].get('start_from_cut')
    assert serve_hits(rallies,events,10,6,[45]) == {10,45}


def moderate_poses():
    players=poses()
    for f in ['6','9']:
        players['frames'][f]=deepcopy(players['frames']['0'])
        for p in players['frames'][f][:3]:
            p['box'][0]+=12
            p['box'][2]+=12
    return players


@pytest.mark.parametrize('fps,scale',[(25,1),(50,1),(25,.5),(50,.5)])
def test_simultaneous_moderate_jump_relative_to_local_motion(fps,scale):
    players=moderate_poses()
    for ps in players['frames'].values():
        for p in ps:p['box']=[x*scale for x in p['box']]
    proposals=pose_cut_proposals(players,fps)
    assert len(proposals)==1
    assert proposals[0]['proposal_kind']=='relative_group_jump'
    assert (proposals[0]['first'],proposals[0]['last'])==(3,6)


@pytest.mark.parametrize('change',['two_players','low_relative_jump','tiny_jump','low_confidence'])
def test_moderate_motion_requires_three_confident_abrupt_changes(change):
    players=moderate_poses()
    if change=='two_players':
        for f in ['6','9']:players['frames'][f][2]=deepcopy(players['frames']['0'][2])
    elif change=='low_relative_jump':
        for p in players['frames']['0']:
            p['box'][0]-=3;p['box'][2]-=3
    elif change=='tiny_jump':
        for f in ['6','9']:
            for p in players['frames'][f][:3]:
                p['box'][0]-=5;p['box'][2]-=5
    elif change=='low_confidence':
        for f in ['6','9']:
            for p in players['frames'][f][:2]:p['conf']=.2
    assert pose_cut_proposals(players,25)==[]


RELATIVE_CASES=json.loads((Path(__file__).parent/'fixtures/amateur_relative_cuts.json').read_text())['cases']


@pytest.mark.parametrize('case',RELATIVE_CASES,ids=lambda c:f"{c['clip_id']}-{c['frame']}")
def test_source_reviewed_subtle_edits_produce_relative_pose_brackets(case):
    original=deepcopy(case)
    proposals=pose_cut_proposals(case['players'],case['fps'])
    matches=[p for p in proposals if p['first']<case['frame']<=p['last']]
    assert len(matches)==1 and matches[0]['proposal_kind']=='relative_group_jump'
    assert case==original
