"""Image evidence must distinguish net motion from ball/player/camera changes."""
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.net_contact import projected_net
from courtlens.pipeline.net_deformation import (
    measure_net_motion, propose_net_deformations, track_end_candidates,
)


def scene(fps=25,scale=.25):
    anchor=round(.48*fps);onset=anchor-round(.08*fps)
    n=anchor+round(.24*fps)+1
    shape=(round(1080*scale),round(1920*scale))
    polygon=np.array([[200,450],[1700,450],[1700,560],[200,560]],np.float32)*scale
    images=[np.full(shape,120,np.uint8) for _ in range(n)]
    for im in images[onset:]:
        cv2.rectangle(im,(round(840*scale),round(520*scale)),
            (round(980*scale),round(540*scale)),30,-1)
    return dict(images=images,first=0,anchor=anchor,fps=fps,scale=scale,polygon=polygon,
        points=[[900*scale,500*scale]]*n,player_boxes=[[] for _ in range(n)]),onset


@pytest.mark.parametrize('fps,scale',[(25,.25),(50,.25),(25,.5),(50,.5)])
def test_local_motion_with_observed_ball_brackets_onset(fps,scale):
    kwargs,onset=scene(fps,scale)
    frame,audit=measure_net_motion(**kwargs)
    assert frame==onset-max(1,round(.04*fps))
    assert audit['reason']=='localized_net_deformation'


@pytest.mark.parametrize('case',['ball_only','player','camera','early_motion',
    'missing_ball','outside_net','missing_image','wrong_shape','too_few_images'])
def test_confounders_or_missing_evidence_abstain(case):
    kw,onset=scene();images=kw['images'];scale=kw['scale']
    if case=='ball_only':
        for i,im in enumerate(images):
            im[:]=120;x,y=kw['points'][i]
            cv2.circle(im,(round(x),round(y)),2,230,-1)
    elif case=='player':
        kw['player_boxes']=[[[800*scale,450*scale,1000*scale,560*scale]] for _ in images]
    elif case=='camera':
        for im in images[onset:]:
            # Broad alternating changes cannot be explained by exposure drift.
            im[::2,:]=50
    elif case=='early_motion':
        images[4][:]=images[-1]
    elif case=='missing_ball':kw['points']=[None]*len(images)
    elif case=='outside_net':kw['points']=[[900*scale,700*scale]]*len(images)
    elif case=='missing_image':images[8]=None
    elif case=='wrong_shape':images[8]=np.zeros((2,2),np.uint8)
    elif case=='too_few_images':kw['images']=images[:2]
    assert measure_net_motion(**kw)[0] is None


def test_uniform_exposure_change_does_not_erase_local_motion():
    kw,onset=scene()
    for im in kw['images'][onset:]:im+=20
    assert measure_net_motion(**kw)[0]==onset-1


def test_brightening_alone_is_not_deformation():
    kw,onset=scene()
    for i,im in enumerate(kw['images']):im[:]=120 if i<onset else 145
    assert measure_net_motion(**kw)[0] is None


CASES=json.loads((Path(__file__).parent/'fixtures/amateur_net_track_ends.json').read_text())['cases']


@pytest.mark.parametrize('case',CASES,ids=lambda c:f"{c['clip_id']}-{c['source_frame']}")
def test_reviewed_track_ends_remain_hypotheses_until_pixels_are_checked(case):
    original=deepcopy(case);spec=get_spec('padel')
    ps={int(k):v for k,v in case['players'].items()}
    candidates=track_end_candidates(case['track'],projected_net(case['calibration'],spec),ps,case['stride'])
    anchor=case['source_frame']-case['source_start_frame']
    assert anchor in [c['frame'] for c in candidates]
    # Lost tracks alone, including the real collisions, produce no contact.
    proposals,audit=propose_net_deformations(case['track'],case['calibration'],spec,ps,
        case['stride'],lambda first,last:[])
    assert proposals==[]
    assert any(a['reason']=='incomplete_video_window' for a in audit)
    assert case==original


@pytest.mark.parametrize('missing',['cut','accepted','calibration','poor_pose','players'])
def test_context_rejection_happens_before_decoding(missing):
    case=deepcopy(CASES[-1]);track=case['track']
    if missing=='cut':track['break_frames']=[case['source_frame']-case['source_start_frame']]
    elif missing=='accepted':track['accepted']=[False]*len(track['accepted'])
    elif missing=='calibration':case['calibration']={}
    elif missing=='poor_pose':case['calibration']['pose_reproj_error_px']=20
    elif missing=='players':case['players']={}
    def reader(first,last):raise AssertionError('context should abstain before source decoding')
    assert propose_net_deformations(track,case['calibration'],get_spec('padel'),
        {int(k):v for k,v in case['players'].items()},case['stride'],reader)[0]==[]
