import cv2
import numpy as np
import pytest

from courtlens.models_ml.ball_localization import ball_localization


def source():
    image = np.zeros((120, 1920, 3), np.uint8)
    image[:] = (180, 40, 10)
    cv2.circle(image, (100, 60), 5, (0, 255, 255), -1)
    return image


def test_nearby_ball_is_distinct_from_centered_ball():
    image = source()
    centered = ball_localization(image, [100, 60])
    displaced = ball_localization(image, [120, 60])
    assert centered['local_yellow_centroid_distance'] == 0
    assert centered['local_yellow_center_inside'] == 1
    assert displaced['local_yellow_center_inside'] == 0
    assert displaced['local_yellow_centroid_distance'] == 20
    assert displaced['local_yellow_nearest_distance'] == 15
    assert centered['local_yellow_area'] == displaced['local_yellow_area']


def test_scale_and_translation_use_visible_pixels_only():
    image = source()
    original = ball_localization(image, [100, 60])
    shifted = np.roll(image, 50, axis=1)
    enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for other in (ball_localization(shifted, [150, 60]),
                  ball_localization(enlarged, [200, 120])):
        for name in original:
            assert other[name] == pytest.approx(original[name], nan_ok=True)


def test_absence_and_image_edge_are_not_components():
    blank = np.zeros((50, 1920, 3), np.uint8)
    features = ball_localization(blank, [0, 0])
    assert features['local_yellow_present'] == features['local_pale_present'] == 0
    assert np.isnan(features['local_yellow_centroid_distance'])
    blank[:] = 255
    features = ball_localization(blank, [0, 0])
    assert features['local_pale_area'] == 33*33
    assert features['local_pale_center_inside'] == 1


@pytest.mark.parametrize('xy', [[-1, 10], [1920, 10], [10, np.nan]])
def test_invalid_center_fails(xy):
    with pytest.raises(ValueError, match='center'):
        ball_localization(source(), xy)
