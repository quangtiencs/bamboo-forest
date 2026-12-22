"""Standalone categorical encoders."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo._base import BambooEstimator
from bamboo._docs import document


@document(
    "Ordered target statistics encoder (CatBoost's target encoding).",
    extra="""
    Notes
    -----
    Every column is treated as categorical. ``transform`` replaces each category
    by the smoothed target mean of its training rows,
    ``(sum_y + prior_weight * prior) / (count + prior_weight)``. ``fit_transform``
    returns the *ordered* statistics instead: each training row is encoded from
    the rows before it in a random permutation only, so a model trained on the
    result does not see its own target (no leakage). As with scikit-learn's
    ``TargetEncoder``, ``fit(X, y).transform(X)`` therefore differs from
    ``fit_transform(X, y)``; use the latter for training data. Missing and unseen
    categories get the prior. The target must be numeric (regression or 0/1).

    Examples
    --------
    >>> import numpy as np
    >>> from bamboo import OrderedTargetEncoder
    >>> X = np.array([[0], [0], [1], [1]])
    >>> enc = OrderedTargetEncoder().fit(X, [1.0, 3.0, 10.0, 12.0])
    >>> enc.transform(np.array([[0], [1], [7]])).round(3).ravel().tolist()
    [3.5, 9.5, 6.5]
    """,
)
class OrderedTargetEncoder(BambooEstimator):
    _estimator_type: ClassVar[str | None] = "transformer"
    _kind: ClassVar[str] = "target_encoder"
    _requires_y: ClassVar[bool] = True
    #: Every column is encoded (read by the schema inference).
    categorical_features: ClassVar[str] = "all"

    def __init__(self, *, prior_weight: float = 1.0, random_state: Any = 0) -> None:
        self.prior_weight = prior_weight
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> OrderedTargetEncoder:
        """Learn the per-category target statistics.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Categorical columns (labels or integer codes).
        y : array-like of shape (n_samples,)
            Numeric target.

        Returns
        -------
        self
        """
        columns, y = self._prepare_fit(X, y)
        self._fit_core(columns, np.asarray(y, dtype=np.float64), None)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Encode with the full training statistics.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Categorical columns.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Encoded values.
        """
        return self._predict_view(X, "transform")

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        """Fit, then return the leakage-free ordered encoding of the training data.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Categorical columns.
        y : array-like of shape (n_samples,)
            Numeric target.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Ordered target statistics.
        """
        self.fit(X, y)
        target = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        return self._predict_view(X, "ordered", target)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Output feature names (one per input column).

        Parameters
        ----------
        input_features : array-like of str, optional
            Input names; defaults to ``feature_names_in_`` or ``x0, x1, ...``.

        Returns
        -------
        ndarray of str
            Feature names.
        """
        self._check_fitted()
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
