import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.floor_timing import apply_late_floor_timing


def fixture():
    case=json.loads((Path(__file__).parent/'fixtures/amateur_contact_fit_bounds.json').read_text())
    floor=dict(frame=13,type='floor_bounce',confidence=1.,court_x=99.,court_y=99.)
    events=[floor,dict(frame=17,type='hit',confidence=.7)]
    proposal=dict(event=floor,frame=11,previous_frame=13,original_confidence=1.,
                  reason='observed_floor_peak_preserved_after_context')
    return events,[proposal],case['points']


def test_real_floor_timestamp_changes_without_reclassification_or_new_events():
    events,proposals,points=fixture();hit=copy.deepcopy(events[1])
    audit=apply_late_floor_timing(events,proposals,points)
    assert len(events)==2 and events[0]['type']=='floor_bounce' and events[0]['frame']==11
    assert events[1]==hit
    assert 'event' not in audit[0] and audit[0]['previous_frame']==13
    assert 'court_x' not in events[0] and 'court_y' not in events[0]
    assert apply_late_floor_timing(events,proposals,points)==[]


@pytest.mark.parametrize('guard',['removed','replaced','retyped','low_confidence','manual',
                                 'changed_timestamp','collision','cross_neighbor','missing_target'])
def test_cannot_resurrect_retype_or_reorder_contacts(guard):
    events,proposals,points=fixture()
    if guard=='removed': events.pop(0)
    if guard=='replaced': events[0]=dict(events[0])
    if guard=='retyped': events[0]['type']='hit'
    if guard=='low_confidence': events[0]['confidence']=.7
    if guard=='manual': events[0]['source']='human'
    if guard=='changed_timestamp': events[0]['frame']=14
    if guard=='collision': events.insert(0,dict(frame=9,type='hit',confidence=.8))
    if guard=='cross_neighbor': proposals[0]['frame']=21
    if guard=='missing_target': points[11]=None
    frozen=copy.deepcopy(events)
    assert apply_late_floor_timing(events,proposals,points)==[]
    assert events==frozen


def test_event_ground_coordinates_are_recomputed_at_the_new_timestamp():
    events,proposals,points=fixture()
    class Mapper:
        def to_court(self,xy): return np.asarray(xy)/100
    apply_late_floor_timing(events,proposals,points,Mapper())
    assert events[0]['court_x']==points[11][0]/100
    assert events[0]['court_y']==points[11][1]/100
