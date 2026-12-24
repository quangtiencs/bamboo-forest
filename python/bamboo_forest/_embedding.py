"""Random tree embeddings."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._docs import document


@document(
    "Totally random trees embedding (scikit-learn ``RandomTreesEmbedding``).",
    overrides={
        "max_depth": ("int", "Depth of every tree."),
        "oblique": (
            "bool",
            "Sparse oblique splits: a drawn numerical feature is combined with others "
            "(varying in the node) into a direction ``Σ ±x_j / s_j`` (``s_j``: the "
            "feature's standard deviation over the training rows), cut at a threshold "
            "uniform between the node's smallest and largest projection.",
        ),
        "oblique_features": (
            "float or None",
            "Average number of features per oblique direction, at least 2 (a fractional "
            "part is the probability of one more feature); ``None`` = 3.",
        ),
    },
    extra="""
    Notes
    -----
    Each sample is encoded by the leaf it reaches in every tree; ``transform`` returns
    the one-hot encoding of those leaves (``n_output_features_`` columns).
    """,
)
class RandomTreesEmbedding(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "transformer"
    _kind: ClassVar[str] = "embedding"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {"sparse_output"}

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        oblique: bool = False,
        oblique_features: float | None = None,
        sparse_output: bool = False,
        categorical_features: Any = "auto",
        text_features: Any = None,
        text_processing: Any = None,
        geo_features: Any = None,
        geo_processing: Any = None,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.oblique = oblique
        self.oblique_features = oblique_features
        self.sparse_output = sparse_output
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> RandomTreesEmbedding:
        """Fit the random trees.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.

        Returns
        -------
        self
        """
        columns, _ = self._prepare_fit(X, None)
        self._fit_core(columns, None, None)
        return self

    @property
    def n_output_features_(self) -> int:
        """Number of columns produced by ``transform``."""
        self._check_fitted()
        return int(self._summary["n_output_features"])

    def apply(self, X: Any) -> np.ndarray:
        """Global one-hot column index of the leaf reached in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_estimators)
            Column indices in ``[0, n_output_features_)``.
        """
        return self._predict_view(X, "leaves").astype(np.int64)

    def transform(self, X: Any) -> Any:
        """One-hot leaf encoding.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix of shape (n_samples, n_output_features)
            Binary encoding with ``n_estimators`` ones per row.
        """
        idx = self.apply(X)
        n, t = idx.shape
        if self.sparse_output:
            from scipy import sparse  # optional dependency

            data = np.ones(n * t, dtype=np.float64)
            indptr = np.arange(0, n * t + 1, t)
            return sparse.csr_matrix(
                (data, idx.ravel(), indptr), shape=(n, self.n_output_features_)
            )
        out = np.zeros((n, self.n_output_features_), dtype=np.float32)
        out[np.arange(n)[:, None], idx] = 1.0
        return out

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit, then transform ``X``.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix
            The embedding of ``X``.
        """
        return self.fit(X, y).transform(X)
