"""Bamboo Random Embeddings."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo._base import BambooEstimator
from bamboo._docs import document


@document(
    "Totally random trees embedding (scikit-learn ``RandomTreesEmbedding``).",
    overrides={"max_depth": ("int", "Depth of every tree.")},
    extra="""
    Notes
    -----
    Each sample is encoded by the leaf it reaches in every tree; ``transform`` returns
    the one-hot encoding of those leaves (``n_output_features_`` columns).
    """,
)
class RandomTreesEmbedding(BambooEstimator):
    _kind: ClassVar[str] = "embedding"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _python_only: ClassVar[frozenset[str]] = BambooEstimator._python_only | {"sparse_output"}

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        sparse_output: bool = False,
        categorical_features: Any = "auto",
        text_features: Any = None,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.sparse_output = sparse_output
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> RandomTreesEmbedding:
        """Fit the random trees.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.
        sample_weight : None
            Not supported; must be ``None``.

        Returns
        -------
        self
        """
        if sample_weight is not None:
            raise NotImplementedError("sample_weight is not supported by RandomTreesEmbedding")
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

    def fit_transform(self, X: Any, y: Any = None, sample_weight: Any = None) -> Any:
        """Fit, then transform ``X``.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.
        sample_weight : None
            Not supported.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix
            The embedding of ``X``.
        """
        return self.fit(X, y, sample_weight).transform(X)
