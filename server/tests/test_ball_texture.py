import cv2
import numpy as np
import pytest
from courtlens.models_ml.ball_texture import ball_texture


def test_texture_distinguishes_internal_detail_from_flat_color():
    smooth = np.full((100, 1920, 3), 120, np.uint8)
    detailed = smooth.copy()
    for y in range(36, 66, 6):
        for x in range(86, 116, 6):
            cv2.circle(detailed, (x, y), 1, (30, 30, 30), -1)
    a, b = (ball_texture(im, [100, 50]) for im in (smooth, detailed))
    assert b['texture_r16_highpass_rms'] > a['texture_r16_highpass_rms'] + .01
    assert b['texture_r16_laplacian_abs_mean'] > a['texture_r16_laplacian_abs_mean']
    assert sum(b[f'texture_r16_pattern_{i}'] for i in range(10)) == pytest.approx(1)


def test_translation_and_resolution_preserve_canonical_texture():
    image = np.full((100, 1920, 3), 80, np.uint8)
    cv2.circle(image, (100, 50), 10, (150, 150, 150), -1)
    original = ball_texture(image, [100, 50])
    shifted = np.roll(image, 70, axis=1)
    enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for values in (ball_texture(shifted, [170, 50]), ball_texture(enlarged, [200, 100])):
        for name,value in original.items():
            assert values[name] == pytest.approx(value, nan_ok=True)


def test_visible_constant_image_edge_does_not_create_texture():
    image = np.full((100, 1920, 3), 180, np.uint8)
    values = ball_texture(image, [0, 0])
    assert 0 < values['texture_r16_coverage'] < 1
    assert values['texture_r16_gradient_mean'] == 0
    assert values['texture_r16_laplacian_abs_mean'] == 0
    assert values['texture_r16_highpass_rms'] == pytest.approx(0, abs=1e-12)


def test_unsupported_neighborhood_is_unknown():
    values = ball_texture(np.zeros((2, 1920, 3), np.uint8), [100, 0])
    assert values['texture_r16_coverage'] == 0
    assert np.isnan(values['texture_r16_gradient_mean'])
    assert np.isnan(values['texture_r16_pattern_0'])


@pytest.mark.parametrize('xy', [[-1, 10], [1920, 10], [10, np.inf]])
def test_invalid_centers_fail(xy):
    with pytest.raises(ValueError, match='center'):
        ball_texture(np.zeros((100, 1920, 3), np.uint8), xy)
