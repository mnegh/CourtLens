import cv2
import numpy as np
import pytest

from courtlens.models_ml.ball_component import component_features, SHAPE_FIELDS
from courtlens.models_ml.ball_localization import ball_localization


def scene(background):
    image = np.full((100, 1920, 3), background, dtype=np.uint8)
    cv2.circle(image, (100, 50), 5, (0, 255, 255), -1)
    return ball_localization(image, [100, 50])


def test_wall_connected_ball_does_not_claim_measured_shape():
    features = scene((40, 170, 170))
    features['frozen_temporal_feature'] = 0.75
    assert features['local_yellow_patch_edge'] == 1
    result = component_features(features)
    assert all(np.isnan(result['local_yellow_'+n]) for n in SHAPE_FIELDS)
    assert result['local_yellow_center_inside'] == 1
    assert result['local_yellow_nearest_distance'] == 0
    assert result['local_yellow_patch_edge'] == 1
    assert result['frozen_temporal_feature'] == 0.75
    assert np.isfinite(features['local_yellow_area'])


def test_isolated_component_preserves_geometry():
    features = scene((180, 30, 0))
    assert features['local_yellow_patch_edge'] == 0
    result = component_features(features)
    for name in SHAPE_FIELDS:
        assert result['local_yellow_'+name] == features['local_yellow_'+name]


def test_position_ablation_removes_geometry_without_changing_other_evidence():
    features = scene((180, 30, 0))
    result = component_features(features, 'position')
    assert len(features)-len(result) == 14
    for key,value in result.items():
        assert value == pytest.approx(features[key], nan_ok=True)


def test_missing_component_does_not_become_an_intact_shape():
    features = scene((180, 30, 0))
    features['local_pale_patch_edge'] = None
    result = component_features(features)
    assert all(np.isnan(result['local_pale_'+n]) for n in SHAPE_FIELDS)


def test_invalid_mode_and_incomplete_inputs_fail():
    with pytest.raises(ValueError, match='ablation'):
        component_features({}, 'unknown')
    with pytest.raises(ValueError, match='missing'):
        component_features({})
    features = scene((180, 30, 0))
    features['local_yellow_patch_edge'] = 0.5
    with pytest.raises(ValueError, match='edge'):
        component_features(features)
