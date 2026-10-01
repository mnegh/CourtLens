"""A crop is an observation source, never an inferred trajectory or score boost."""
import pytest

from courtlens.pipeline.crop_candidates import replace_crop_candidates, augment_crop_candidates, merge_crop_candidates


def test_real_forehand_crop_replaces_shoe_with_observed_ball():
    original = [[1055.9, 487.4, .80], [718.9, 548.8, .34]]
    cropped = [[1019.7, 479., .90]]
    assert replace_crop_candidates(original, cropped, [539, 167, 960, 540]) == cropped
    assert original[0][0] == 1055.9  # Caller-owned evidence remains unchanged.


def test_border_uses_full_frame_context_and_avoids_duplicate_crop_blobs():
    original = [[2, 50, .8], [50, 50, .9], [99, 50, .6], [130, 50, .7]]
    cropped = [[2, 50, .95], [51, 50, .85], [99, 50, .9]]
    assert replace_crop_candidates(original, cropped, [0, 0, 100, 100]) == [
        [51, 50, .85], [2, 50, .8], [130, 50, .7], [99, 50, .6]]


def test_missing_crop_detection_is_not_interpolated_or_backfilled():
    assert replace_crop_candidates([[50, 50, .9]], [], [0, 0, 100, 100]) == []


def test_global_limit_does_not_discard_low_score_crop_ball():
    outside = [[200+i, 50, .9] for i in range(3)]
    result = replace_crop_candidates(outside, [[50, 50, .3]], [0, 0, 100, 100])
    assert len(result) == 4
    assert result[-1] == [50, 50, .3]


@pytest.mark.parametrize('bounds,margin', [([0, 0, 0, 100], .05),
    ([0, 0, 100, 100], .5), ([0, 0, 100, 100], -.1), ([0, 0, float('nan'), 100], .05)])
def test_invalid_crop_configuration_fails(bounds, margin):
    with pytest.raises(ValueError):
        replace_crop_candidates([], [], bounds, margin_fraction=margin)


def test_augmentation_keeps_ball_evidence_when_crop_misses_it():
    original = [[50, 50, .9], [200, 50, .7]]
    assert augment_crop_candidates(original, [], [0, 0, 100, 100]) == original


def test_corroboration_preserves_measured_centroid_and_confidence():
    original = [[50, 50, .6]]
    cropped = [[52, 51, .95], [75, 75, .4]]
    result = augment_crop_candidates(original, cropped, [0, 0, 100, 100])
    assert result == [[50, 50, .6], [75, 75, .4]]
    result[0][0] = 0
    assert original == [[50, 50, .6]] and cropped == [[52, 51, .95], [75, 75, .4]]


def test_augmentation_retains_distinct_alternatives_and_full_frame_border():
    original = [[2, 50, .8], [50, 50, .7]]
    cropped = [[3, 50, .99], [65, 50, .6], [90, 50, .3]]
    assert augment_crop_candidates(original, cropped, [0, 0, 100, 100]) == [
        [2, 50, .8], [50, 50, .7], [65, 50, .6], [90, 50, .3]]


@pytest.mark.parametrize('radius', [-1, float('nan'), float('inf')])
def test_augmentation_rejects_invalid_agreement_radius(radius):
    with pytest.raises(ValueError):
        augment_crop_candidates([], [], [0, 0, 100, 100], agreement_px=radius)


def test_stronger_crop_measurement_survives_weak_original_duplicate():
    original = [[1049.47, 487.72, .82], [1011.22, 487.84, .43]]
    cropped = [[1012.13, 487.09, .88]]
    result = merge_crop_candidates(original, cropped, [539, 167, 960, 540])
    assert result == [cropped[0], original[0]]
    result[0][0] = 0
    assert cropped == [[1012.13, 487.09, .88]]
    assert original == [[1049.47, 487.72, .82], [1011.22, 487.84, .43]]


def test_merge_preserves_stronger_original_and_unmatched_crop_miss():
    original = [[50, 50, .9], [80, 80, .4]]
    assert merge_crop_candidates(original, [[52, 51, .8]], [0, 0, 100, 100]) == original
    assert merge_crop_candidates(original, [], [0, 0, 100, 100]) == original


def test_merge_does_not_transfer_confidence_or_average_centres():
    assert merge_crop_candidates([[50, 50, .6]], [[52, 51, .95], [54, 52, .8]],
                                 [0, 0, 100, 100]) == [[52, 51, .95]]


def test_merge_keeps_original_on_ties_and_ignores_crop_border():
    original = [[50, 50, .8], [2, 50, .7]]
    assert merge_crop_candidates(original, [[51, 51, .8], [3, 50, .99]],
                                 [0, 0, 100, 100]) == original


@pytest.mark.parametrize('radius', [-1, float('nan'), float('inf')])
def test_merge_rejects_invalid_agreement_radius(radius):
    with pytest.raises(ValueError):
        merge_crop_candidates([], [], [0, 0, 100, 100], agreement_px=radius)


def test_strong_support_keeps_original_when_both_views_have_same_strength():
    original = [[25, 25, .81], [75, 75, .76]]
    cropped = [[27, 26, .95], [73, 75, .77]]
    assert merge_crop_candidates(original, cropped, [0, 0, 100, 100],
                                 strong_support_only=True) == original


def test_strong_support_promotes_actual_strong_measurement_and_keeps_distinct_paths():
    original = [[25, 25, .4], [75, 75, .8]]
    cropped = [[27, 26, .8], [73, 75, .99], [50, 50, .3]]
    assert merge_crop_candidates(original, cropped, [0, 0, 100, 100],
                                 strong_support_only=True) == [
        [27, 26, .8], [75, 75, .8], [50, 50, .3]]
