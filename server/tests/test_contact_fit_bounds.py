import json
from pathlib import Path

import pytest

from courtlens.pipeline.events import contact_fit_bounds, refine_kink_frame


def test_following_hit_cannot_drag_an_observed_floor_bounce_into_the_gap():
    case=json.loads((Path(__file__).parent/'fixtures/amateur_contact_fit_bounds.json').read_text())
    original=case['events'][0]
    kwargs=dict(hi=14,accepted=case['accepted'])
    assert refine_kink_frame(case['points'],original,segment_bounds=(0,30),**kwargs)==13
    bounds=contact_fit_bounds((0,30),case['events'],0)
    assert refine_kink_frame(case['points'],original,segment_bounds=bounds,**kwargs)==original


@pytest.mark.parametrize('segment,frames,index,expected', [
    ((0,100),[20,40,60],1,(21,59)),
    ((30,50),[20,40,60],1,(30,50)),
    ((0,100),[20,40],0,(0,39)),
    ((0,100),[20,40],1,(21,100)),
    ((10,50),[20],0,(10,50)),
    ((10,50),[20,20],0,(10,19)),
])
def test_nearest_contacts_and_existing_identity_limits(segment,frames,index,expected):
    assert contact_fit_bounds(segment,frames,index)==expected


def test_values_beyond_following_contact_do_not_influence_refinement():
    case=json.loads((Path(__file__).parent/'fixtures/amateur_contact_fit_bounds.json').read_text())
    bounds=contact_fit_bounds((0,30),case['events'],0)
    before=refine_kink_frame(case['points'],11,hi=14,accepted=case['accepted'],segment_bounds=bounds)
    for f in range(17,len(case['points'])):
        case['points'][f]=[5000+f*100,-4000]
        case['accepted'][f]=True
    assert refine_kink_frame(case['points'],11,hi=14,accepted=case['accepted'],segment_bounds=bounds)==before
