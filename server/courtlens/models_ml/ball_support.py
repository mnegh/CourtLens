"""Offline control for extrapolation beyond observed training feature ranges."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TrainingRangeBounds(TransformerMixin, BaseEstimator):
    """Clamp finite features to training minima/maxima, preserving missingness.

    Bounds describe observed feature support, not physical limits or confidence.
    A column absent throughout training stays unknown at inference. Fit this
    transformer only on the same training fold as the downstream classifier.
    """

    @staticmethod
    def _array(values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError('expected a matrix with at least one feature')
        if np.any(np.isinf(values)):
            raise ValueError('infinite features are invalid; use NaN for missing evidence')
        return values

    def fit(self, X, y=None):
        values = self._array(X)
        if len(values) == 0:
            raise ValueError('training rows must not be empty')
        self.n_features_in_ = values.shape[1]
        self.supported_ = np.any(np.isfinite(values), axis=0)
        self.lower_ = np.full(self.n_features_in_, np.nan)
        self.upper_ = np.full(self.n_features_in_, np.nan)
        for column in np.flatnonzero(self.supported_):
            finite = values[np.isfinite(values[:, column]), column]
            self.lower_[column] = finite.min()
            self.upper_[column] = finite.max()
        return self

    def transform(self, X):
        check_is_fitted(self, ('lower_', 'upper_', 'supported_', 'n_features_in_'))
        values = self._array(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError('feature count differs from training')
        return np.clip(values, self.lower_, self.upper_)
