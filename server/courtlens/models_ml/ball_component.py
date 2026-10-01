"""Offline ablations of censored color-component measurements.

A component touching the crop edge is not fully observed. Its centroid and
shape can describe connected background rather than an isolated ball. Treat
these measurements as unknown; retain local pixel evidence and the edge flag.
This is an input transformation, never a ball acceptance or rejection rule.
"""
import numpy as np


SHAPE_FIELDS = ('centroid_distance', 'area', 'width', 'height',
                'elongation', 'fill', 'rms_distance')


def component_features(features, mode='censored'):
    """Return independent features for one predeclared offline ablation.

    ``censored`` masks seven geometry fields for each edge-touching component.
    ``position`` omits those geometry fields for all components. Other frozen
    appearance, temporal and pose descriptors are unchanged. Missing flags
    remain missing and are never interpreted as evidence of an intact object.
    """
    if mode not in ('censored', 'position'):
        raise ValueError('unknown component ablation')
    result = dict(features)
    for color in ('yellow', 'pale'):
        prefix = f'local_{color}_'
        required = [prefix+'patch_edge', *(prefix+n for n in SHAPE_FIELDS)]
        if any(key not in features for key in required):
            raise ValueError('missing localization component descriptors')
        edge = features[prefix+'patch_edge']
        if mode == 'position':
            for name in SHAPE_FIELDS:
                del result[prefix+name]
        elif edge is None or not np.isfinite(edge) or edge == 1:
            for name in SHAPE_FIELDS:
                result[prefix+name] = np.nan
        elif edge != 0:
            raise ValueError('invalid component edge flag')
    return result
