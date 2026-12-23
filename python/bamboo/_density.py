"""Bamboo Density Estimation."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo._base import BambooEstimator
from bamboo._docs import document


class _BaseDensity(BambooEstimator):
    _estimator_type: ClassVar[str | None] = "density_estimator"
    _kind: ClassVar[str] = "density"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}

    def fit(self, X: Any, y: Any = None) -> _BaseDensity:
        """Fit on unlabeled numerical data.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data (numerical features only, no missing values).
        y : None
            Ignored.

        Returns
        -------
        self
        """
        columns, _ = self._prepare_fit(X, None)
        self._fit_core(columns, None, None, self._density_extra())
        return self

    def _density_extra(self) -> dict[str, Any]:
        return {}

    def density(self, X: Any) -> np.ndarray:
        """Estimated probability density (0 outside the training bounding box).

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.

        Returns
        -------
        ndarray of shape (n_samples,)
            Densities.
        """
        return self._predict_view(X, "density")[:, 0]

    def score_samples(self, X: Any) -> np.ndarray:
        """Log-density of each sample (``-inf`` outside the support).

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-densities.
        """
        with np.errstate(divide="ignore"):
            return np.log(self.density(X))

    def score(self, X: Any, y: Any = None) -> float:
        """Total log-likelihood of ``X``.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.
        y : None
            Ignored.

        Returns
        -------
        float
            Sum of log-densities.
        """
        return float(np.sum(self.score_samples(X)))


@document(
    "Density estimation tree (Ram & Gray, KDD 2011), the algorithm of mlpack's DET.",
    overrides={"max_depth": ("int or None", "Maximum depth; ``None`` = unlimited.")},
    extra="""
    Notes
    -----
    Piecewise-constant density: a leaf holding ``n_l`` of ``N`` points in a box of
    volume ``V_l`` has density ``n_l / (N V_l)``. Splits minimise the integrated
    squared error.
    """,
)
class DensityTree(_BaseDensity):
    def __init__(
        self,
        *,
        min_leaf_size: int = 5,
        max_leaf_size: int = 10,
        max_depth: int | None = None,
        prune_alpha: float = 0.0,
        cv_folds: int = 0,
        splitter: str = "best",
        tail_weight: float = 1e-3,
        leaf_model: str = "constant",
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.min_leaf_size = min_leaf_size
        self.max_leaf_size = max_leaf_size
        self.max_depth = max_depth
        self.prune_alpha = prune_alpha
        self.cv_folds = cv_folds
        self.splitter = splitter
        self.tail_weight = tail_weight
        self.leaf_model = leaf_model
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _density_extra(self) -> dict[str, Any]:
        return {"n_trees": 1}


@document(
    "Density estimation forest: bagged, feature-randomised density estimation trees.",
    overrides={"max_depth": ("int or None", "Maximum depth; ``None`` = unlimited.")},
    extra="""
    Notes
    -----
    Averaging many randomised trees smooths the piecewise-constant estimate of a
    single tree and lowers its variance (cf. random-forest density estimation,
    Wen & Hang, ICML 2022).
    """,
)
class DensityForest(_BaseDensity):
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_leaf_size: int = 5,
        max_leaf_size: int = 20,
        max_depth: int | None = None,
        max_features: str | int | float | None = None,
        sample_fraction: float = 0.5,
        prune_alpha: float = 0.0,
        cv_folds: int = 0,
        splitter: str = "best",
        tail_weight: float = 1e-3,
        leaf_model: str = "constant",
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_leaf_size = min_leaf_size
        self.max_leaf_size = max_leaf_size
        self.max_depth = max_depth
        self.max_features = max_features
        self.sample_fraction = sample_fraction
        self.prune_alpha = prune_alpha
        self.cv_folds = cv_folds
        self.splitter = splitter
        self.tail_weight = tail_weight
        self.leaf_model = leaf_model
        self.n_jobs = n_jobs
        self.random_state = random_state
