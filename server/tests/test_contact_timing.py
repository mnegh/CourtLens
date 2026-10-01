import json
from pathlib import Path
import numpy as np
import pytest
from courtlens.pipeline.contact_timing import refine_occluded_contact


@pytest.mark.parametrize('fps',[25,30,50,60])
def test_curved_paths_recover_contact_inside_short_gap(fps):
    f=fps;t=(np.arange(3*fps)-f)/fps
    incoming=np.column_stack([800+300*t+160*t*t,400+100*t+40*t*t])
    outgoing=np.column_stack([800-650*t+220*t*t,400+500*t+90*t*t])
    points=np.where((t<=0)[:,None],incoming,outgoing).tolist()
    half=max(1,round(.04*fps));accepted=[abs(i-f)>half for i in range(len(t))]
    old=f-half-1
    new,audit=refine_occluded_contact(points,accepted,old,fps,1920,(0,len(t)-1))
    assert abs(new-f)<=1 and audit is not None
    assert all(accepted[g] for g in audit['observed_frames'])
    assert refine_occluded_contact(points,accepted,f,fps,1920,(0,len(t)-1))==(f,None)


def test_no_contact_invented_on_smooth_arc_or_across_boundaries():
    f=30;t=(np.arange(90)-f)/30
    points=np.column_stack([800+300*t,400+100*t*t]).tolist()
    accepted=[not 29<=i<=31 for i in range(90)]
    assert refine_occluded_contact(points,accepted,28,30,1920,(0,89))==(28,None)
    fixture=json.loads((Path(__file__).parent/'fixtures/amateur_occluded_overhead.json').read_text())
    tr=fixture['track'];old=fixture['event_frame'];points=tr['points_raw'];accepted=tr['accepted']
    for bounds in [(0,old+2),(old,len(points)-1)]:
        assert refine_occluded_contact(points,accepted,old,tr['fps'],tr['width'],bounds)==(old,None)
    assert refine_occluded_contact(points,None,old,25,1920,(0,len(points)-1))==(old,None)
    assert refine_occluded_contact(points,accepted,old,25,1920,(0,len(points)-1),hi=old)==(old,None)


def test_visual_overhead_moves_inside_independently_reviewed_interval():
    fixture=json.loads((Path(__file__).parent/'fixtures/amateur_occluded_overhead.json').read_text())
    t=fixture['track'];old=fixture['event_frame']
    new,audit=refine_occluded_contact(t['points_raw'],t['accepted'],old,t['fps'],t['width'],(0,len(t['points_raw'])-1))
    absolute=new+fixture['source_start_frame']
    assert fixture['reference_contact'][0]<=absolute<=fixture['reference_contact'][1]
    assert audit is not None
