import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from courtlens.models_ml.ball_support import TrainingRangeBounds


def test_bounds_use_training_only_and_preserve_inputs():
    train = np.array([[1., 10.], [3., 20.]])
    original = train.copy()
    bounds = TrainingRangeBounds().fit(train)
    np.testing.assert_array_equal(bounds.transform(train), train)
    outside = np.array([[-100., 1000.], [2., 15.]])
    np.testing.assert_array_equal(bounds.transform(outside), [[1., 20.], [2., 15.]])
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(outside, [[-100., 1000.], [2., 15.]])
    np.testing.assert_array_equal(bounds.lower_, [1., 10.])
    np.testing.assert_array_equal(bounds.upper_, [3., 20.])


def test_missing_and_constant_columns_stay_supported_only_by_training():
    bounds = TrainingRangeBounds().fit([[np.nan, 7., 1.], [np.nan, 7., np.nan]])
    np.testing.assert_allclose(bounds.transform([[999., 8., np.nan], [np.nan, np.nan, 100.]]),
                               [[np.nan, 7., np.nan], [np.nan, np.nan, 1.]], equal_nan=True)


def test_serialized_bounds_reproduce_inference(tmp_path):
    bounds = TrainingRangeBounds().fit([[0., np.nan], [2., 4.]])
    path = tmp_path / 'bounds.joblib'
    joblib.dump(bounds, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(restored.transform([[5., 9.]]), [[2., 4.]])


def test_requires_fit_and_consistent_feature_count():
    with pytest.raises(NotFittedError):
        TrainingRangeBounds().transform([[1.]])
    bounds = TrainingRangeBounds().fit([[1., 2.]])
    with pytest.raises(ValueError, match='feature count'):
        bounds.transform([[1.]])


@pytest.mark.parametrize('values', [[], [[np.inf]], [[-np.inf]], [[]]])
def test_rejects_invalid_training(values):
    with pytest.raises(ValueError):
        TrainingRangeBounds().fit(values)


def test_rejects_infinite_inference():
    with pytest.raises(ValueError, match='infinite'):
        TrainingRangeBounds().fit([[1.]]).transform([[np.inf]])
