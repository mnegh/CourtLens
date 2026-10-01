"""Decoder probes must not silently loosen production detection thresholds."""
import numpy as np
import pytest

from courtlens.models_ml.wasb import _blobs


def test_defaults_keep_only_three_strongest_candidates():
    heatmap = np.zeros((30, 30), np.float32)
    for x, score in [(2, .9), (8, .8), (14, .7), (20, .6), (26, .1)]:
        heatmap[10, x] = score
    assert [c[0] for c in _blobs(heatmap)] == [2, 8, 14]
    assert [c[0] for c in _blobs(heatmap, max_candidates=20)] == [2, 8, 14, 20]
    assert [c[0] for c in _blobs(heatmap, threshold=.05, max_candidates=20)] == [2, 8, 14, 20, 26]
    # Explicit diagnostics must not alter a subsequent default call.
    assert len(_blobs(heatmap)) == 3


def test_lower_threshold_changes_centroid_but_keeps_peak_confidence():
    heatmap = np.zeros((8, 8), np.float32)
    heatmap[4, 3:5] = [.9, .1]
    assert _blobs(heatmap)[0][:2] == (3., 4.)
    x, y, score = _blobs(heatmap, threshold=.05)[0]
    assert x == pytest.approx(3.1)
    assert y == pytest.approx(4.)
    assert score == pytest.approx(.9)


def test_empty_heatmap_does_not_create_a_ball():
    assert _blobs(np.zeros((8, 8), np.float32), threshold=.05, max_candidates=20) == []


@pytest.mark.parametrize('options', [{'threshold': -1}, {'threshold': 1.1},
                                   {'threshold': float('nan')}, {'max_candidates': 0}])
def test_invalid_probe_configuration_fails(options):
    with pytest.raises(ValueError):
        _blobs(np.zeros((8, 8), np.float32), **options)
