"""Local supervision for partially reviewed ball-detector images.

A positive says a ball center is somewhere within the reviewed tolerance disk.
A negative excludes a center only inside its reviewed disk. Every other pixel
and every unlabeled frame has zero direct loss; it is never implicit background.
"""
import math

import torch
from torch.nn import functional as F


def region_pixels(xy, tolerance, width, height, output_width=512, output_height=288):
    """Heatmap lattice locations inside a disk measured in source pixels.

Coordinates use the detector decoder's inverse scale. An empty disk cannot be
silently enlarged: it supplies no representable location at this resolution.
"""
    if (len(xy) != 2 or not all(math.isfinite(v) for v in xy)
            or not math.isfinite(tolerance) or tolerance <= 0
            or min(width,height,output_width,output_height) <= 0
            or not 0 <= xy[0] < width or not 0 <= xy[1] < height):
        raise ValueError('invalid source region')
    sx,sy=width/output_width,height/output_height
    x0=max(0,math.ceil((xy[0]-tolerance)/sx));x1=min(output_width-1,math.floor((xy[0]+tolerance)/sx))
    y0=max(0,math.ceil((xy[1]-tolerance)/sy));y1=min(output_height-1,math.floor((xy[1]+tolerance)/sy))
    pixels=[(y,x) for y in range(y0,y1+1) for x in range(x0,x1+1)
            if (x*sx-xy[0])**2+(y*sy-xy[1])**2 <= tolerance**2]
    if not pixels:
        raise ValueError('reviewed disk has no heatmap lattice point')
    return pixels


def validate_regions(regions, frames, height, width):
    """Reject contradictory targets after projection to the heatmap lattice."""
    occupied={}
    for r in regions:
        f=r['frame_index']
        if r['label'] not in (0,1) or not isinstance(f,int) or not 0<=f<frames or not r['pixels']:
            raise ValueError('invalid sparse target')
        if not math.isfinite(r.get('weight',1.)) or r.get('weight',1.)<=0:
            raise ValueError('invalid target weight')
        for y,x in r['pixels']:
            if not isinstance(y,int) or not isinstance(x,int) or not 0<=y<height or not 0<=x<width:
                raise ValueError('target pixel outside heatmap')
            key=(f,y,x)
            if key in occupied and occupied[key]!=r['label']:
                raise ValueError('conflicting sparse targets')
            occupied[key]=r['label']


def sparse_ball_loss(logits, regions):
    """Weighted sum of local binary losses for one three-frame window.

Positive: at least one center inside the tolerance disk (max-logit pooling).
Negative: penalize positive logits only at the reviewed lattice locations.
Weights are supplied by the caller after train/upload exclusion. This returns
a sum so batch composition does not silently change the weighting objective.
"""
    if logits.ndim != 3:
        raise ValueError('expected frame, height, width logits')
    validate_regions(regions,*logits.shape)
    loss=logits.sum()*0
    for region in regions:
        ys,xs=zip(*region['pixels'])
        values=logits[region['frame_index'],list(ys),list(xs)]
        term=F.softplus(-values.max()) if region['label']==1 else F.softplus(values).mean()
        loss=loss+region.get('weight',1.)*term
    return loss
