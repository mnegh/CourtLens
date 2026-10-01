"""Sparse reviewed labels must never turn unreviewed pixels into background."""
import pytest
import torch

from courtlens.models_ml.ball_sparse_supervision import region_pixels,sparse_ball_loss,validate_regions


def test_unreviewed_pixels_and_neighbor_frames_have_zero_direct_gradient():
    logits=torch.zeros((3,8,8),requires_grad=True)
    regions=[dict(frame_index=1,label=1,pixels=[(2,3)],weight=.7),
             dict(frame_index=1,label=0,pixels=[(5,5),(5,6)],weight=.3)]
    sparse_ball_loss(logits,regions).backward()
    assert logits.grad[1,2,3]<0 and logits.grad[1,5,5]>0
    allowed=torch.zeros_like(logits,dtype=torch.bool)
    allowed[1,2,3]=True;allowed[1,5,5:7]=True
    assert torch.count_nonzero(logits.grad[~allowed])==0


def test_positive_tolerance_requires_one_center_not_an_all_positive_disk():
    logits=torch.zeros((3,4,4),requires_grad=True)
    with torch.no_grad():logits[1,1,2]=2
    sparse_ball_loss(logits,[dict(frame_index=1,label=1,pixels=[(1,1),(1,2)])]).backward()
    assert logits.grad[1,1,2]<0 and logits.grad[1,1,1]==0


def test_no_labels_means_no_loss_or_gradient():
    logits=torch.randn(3,4,4,requires_grad=True)
    loss=sparse_ball_loss(logits,[]);loss.backward()
    assert loss.item()==0 and torch.count_nonzero(logits.grad)==0


def test_unreviewed_logits_do_not_change_loss():
    logits=torch.zeros(3,4,4)
    regions=[dict(frame_index=0,label=0,pixels=[(1,1)])]
    before=sparse_ball_loss(logits,regions)
    logits[1:]=100;logits[0,3,3]=-100
    assert sparse_ball_loss(logits,regions)==before


def test_loss_weights_are_additive_across_batch_partitions():
    logits=torch.zeros(3,4,4)
    a=dict(frame_index=0,label=1,pixels=[(1,1)],weight=.2)
    b=dict(frame_index=2,label=0,pixels=[(2,2)],weight=.8)
    assert sparse_ball_loss(logits,[a,b])==pytest.approx((sparse_ball_loss(logits,[a])+sparse_ball_loss(logits,[b])).item())


def test_projection_uses_source_distance_and_does_not_enlarge_small_disks():
    pixels=region_pixels([100.,150.],5.,200,300,100,100)
    assert all((x*2-100)**2+(y*3-150)**2<=25 for y,x in pixels)
    with pytest.raises(ValueError,match='no heatmap'):
        region_pixels([1.,1.],.1,200,200,10,10)


def test_opposite_labels_at_one_heatmap_cell_are_rejected():
    with pytest.raises(ValueError,match='conflicting'):
        validate_regions([dict(frame_index=0,label=k,pixels=[(1,1)]) for k in [0,1]],3,4,4)


@pytest.mark.parametrize('weight',[0,-1,float('nan')])
def test_invalid_weights_rejected(weight):
    with pytest.raises(ValueError):
        sparse_ball_loss(torch.zeros(3,4,4),[dict(frame_index=0,label=1,pixels=[(1,1)],weight=weight)])
