"""Isolation forest."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import BambooForestEstimator, check_sample_weight
from bamboo_forest._data import n_rows
from bamboo_forest._docs import document


@document(
    "Isolation forest anomaly detector, scikit-learn compatible.\n\n"
    "``method='standard'`` is the original algorithm (Liu, Ting & Zhou 2008);\n"
    "``method='extended'`` cuts with random hyperplanes (Hariri, Kind & Brunner 2021),\n"
    "which also detects points that are only abnormal across features;\n"
    "``method='sciforest'`` (Liu, Ting & Zhou 2010) picks the best of several\n"
    "hyperplanes by standard-deviation gain and adds a range check, which separates\n"
    "clustered anomalies; ``method='generalized'`` (Lesouple et al. 2021) cuts each\n"
    "random hyperplane within the projections of the node's rows, so no branch is empty.",
    overrides={
        "max_samples": (
            "'auto', int or float",
            "Rows per tree: ``'auto'`` = min(256, n_samples), an absolute count or a fraction.",
        )
    },
    extra="""
    Notes
    -----
    ``score_samples`` returns ``-2^(-E[h(x)] / c(max_samples))`` (lower is more
    abnormal), and ``decision_function = score_samples - offset_``, exactly as in
    scikit-learn.
    """,
)
class IsolationForest(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "outlier_detector"
    _kind: ClassVar[str] = "isolation"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {
        "max_samples",
        "contamination",
    }

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        method: str = "standard",
        extension_level: int | None = None,
        n_hyperplanes: int | None = None,
        max_samples: str | int | float = "auto",
        contamination: str | float = "auto",
        bootstrap: bool = False,
        categorical_features: Any = "auto",
        text_features: Any = None,
        text_processing: Any = None,
        geo_features: Any = None,
        geo_processing: Any = None,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.method = method
        self.extension_level = extension_level
        self.n_hyperplanes = n_hyperplanes
        self.max_samples = max_samples
        self.contamination = contamination
        self.bootstrap = bootstrap
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> IsolationForest:
        """Fit on unlabeled data.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative row weights. Each tree's subsample is drawn with
            probabilities proportional to them, so integer weights act like
            repeated rows; ``contamination`` then uses a weighted quantile.

        Returns
        -------
        self
        """
        columns, _ = self._prepare_fit(X, None)
        n = n_rows(X)
        if n < 2:
            raise ValueError(f"IsolationForest needs at least 2 samples, got {n} sample")
        ms = self.max_samples
        if ms == "auto":
            max_samples = None
        elif isinstance(ms, float):
            max_samples = max(2, round(ms * n))
        else:
            max_samples = int(ms)
        contamination = None if self.contamination == "auto" else float(self.contamination)
        self._fit_core(
            columns,
            None,
            check_sample_weight(sample_weight, n),
            {"max_samples": max_samples, "contamination": contamination},
        )
        return self

    @property
    def offset_(self) -> float:
        """Threshold subtracted from ``score_samples`` in ``decision_function``."""
        self._check_fitted()
        return float(self._summary["offset"])

    @property
    def max_samples_(self) -> int:
        """Actual number of rows per tree."""
        self._check_fitted()
        return int(self._summary["max_samples"])

    def score_samples(self, X: Any) -> np.ndarray:
        """Opposite of the anomaly score (lower = more abnormal).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Scores in ``[-1, 0)``.
        """
        return self._predict_view(X, "score_samples")[:, 0]

    def decision_function(self, X: Any) -> np.ndarray:
        """``score_samples(X) - offset_``; negative values are outliers.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Decision values.
        """
        return self._predict_view(X, "decision_function")[:, 0]

    def predict(self, X: Any) -> np.ndarray:
        """``-1`` for outliers, ``1`` for inliers.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels.
        """
        return np.where(self.decision_function(X) < 0, -1, 1)

    def fit_predict(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit and label the training data.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.

        Returns
        -------
        ndarray of shape (n_samples,)
            ``-1`` / ``1`` labels.
        """
        return self.fit(X).predict(X)
