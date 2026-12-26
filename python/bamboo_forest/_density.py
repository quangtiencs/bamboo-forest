"""Density estimation forests."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import BambooForestEstimator, _seed
from bamboo_forest._data import Schema
from bamboo_forest._docs import document


@document(
    "Density estimation forest: bagged, feature-randomised density estimation trees.",
    overrides={"max_depth": ("int or None", "Maximum depth; ``None`` = unlimited.")},
    extra="""
    Notes
    -----
    Each tree is a density estimation tree (DET, Ram & Gray, KDD 2011): a leaf holding
    ``n_l`` of ``N`` points in a box of volume ``V_l`` has density ``n_l / (N V_l)``,
    and splits minimise the integrated squared error. Averaging many randomised trees
    smooths the piecewise-constant estimate of a single tree and lowers its variance
    (cf. random-forest density estimation, Wen & Hang, ICML 2022). A single tree on
    all rows is ``DensityForest(n_estimators=1, sample_fraction=1.0)``, best combined with
    ``cv_folds`` pruning; it can win on flat densities with sharp edges.
    """,
)
class DensityForest(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "density_estimator"
    _kind: ClassVar[str] = "density"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}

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
        rotation: bool = False,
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
        self.rotation = rotation
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> DensityForest:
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
        self._fit_core(columns, None, None, {})
        return self

    def density(self, X: Any) -> np.ndarray:
        """Estimated probability density.

        Far from the data the density underflows to 0 (outside every tree's box
        only the ``tail_weight`` Gaussian remains); :meth:`score_samples` keeps
        its logarithm finite.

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
        """Log-density of each sample, computed in log space.

        Finite everywhere when ``tail_weight > 0``; ``-inf`` outside the trees'
        boxes when ``tail_weight=0``.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-densities.
        """
        return self._predict_view(X, "log_density")[:, 0]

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
    "Adversarial random forest: a density and generator for mixed tabular data.",
    overrides={
        "n_estimators": ("int", "Number of trees of the discriminator forest."),
        "min_samples_leaf": (
            "int",
            "Minimum number of training rows in a leaf of the final forest: the split "
            "isolating a smaller leaf is removed after training.",
        ),
        "max_features": (
            "{'sqrt', 'log2', 'all'}, int, float or None",
            "Candidate features per node of the discriminator: a rule, a count, or a "
            "fraction. ``None`` = all.",
        ),
        "max_iter": (
            "int",
            "Maximum number of discriminators trained after the first one (rounds of "
            "the adversarial loop).",
        ),
        "delta": (
            "float",
            "The loop stops once the discriminator's out-of-bag accuracy is at most "
            "``0.5 + delta``, in ``[0, 0.5)``.",
        ),
        "smoothing": (
            "float",
            "Pseudo-rows added to every leaf's shares of categories and missing "
            "values, spread by their overall frequencies (an m-estimate): a category "
            "or missing value seen in training keeps a positive probability wherever "
            "it can fall. ``0`` uses the leaf's frequencies alone.",
        ),
    },
    extra="""
    Notes
    -----
    Adversarial random forests (Watson, Blesch, Kapar & Wright, AISTATS 2023). A
    random forest learns to tell the data from synthetic rows; the synthetic rows are
    redrawn from the forest's leaves (each feature independently within a leaf) and
    the forest retrained until it can no longer tell them apart (out-of-bag accuracy
    at most ``0.5 + delta``), after ``max_iter`` rounds, or when the accuracy stops
    falling. The features are then close to independent within each leaf, so every
    leaf models them as a product of univariate distributions: a normal truncated to
    the leaf's interval for numerical features, the leaf's frequencies for
    categorical ones, and the leaf's share of missing values. The density is the
    average over trees of the coverage-weighted leaf density, and
    :meth:`sample` draws a tree, a leaf by coverage, then every feature.

    Unlike :class:`DensityForest`, it takes categorical features and missing values
    and can generate data. Categories unseen in training count as missing values.

    Leaves of at least 2 rows (the default) suit real data, whose tied values make
    narrow leaves; on smooth data, ``min_samples_leaf=5`` gives a slightly higher
    log-likelihood. A fit costs 10 to 40 times one of :class:`DensityForest`: fewer
    trees (``n_estimators=20``, about five times faster; pair them with
    ``min_samples_leaf=5``, as narrow leaves averaged over few trees can give a few
    rows extreme log-densities) or a shorter loop (``max_iter``, ``delta``) shorten
    it. See :doc:`/algorithms/unsupervised`.
    """,
)
class AdversarialRandomForest(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "density_estimator"
    _kind: ClassVar[str] = "arf"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_samples_leaf: int = 2,
        max_features: str | int | float | None = "sqrt",
        max_iter: int = 10,
        delta: float = 0.0,
        smoothing: float = 1.0,
        categorical_features: str | Sequence[Any] | None = "auto",
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_iter = max_iter
        self.delta = delta
        self.smoothing = smoothing
        self.categorical_features = categorical_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> AdversarialRandomForest:
        """Fit on unlabeled data.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data: numerical and categorical columns, missing values allowed.
        y : None
            Ignored.

        Returns
        -------
        self
        """
        columns, _ = self._prepare_fit(X, None)
        vectors = sorted({f.source for f in self._schema.features if f.vector_index is not None})
        if vectors:
            raise ValueError(f"vector columns are not supported: {vectors}")
        self._fit_core(columns, None, None, {})
        return self

    @property
    def accuracies_(self) -> np.ndarray:
        """Out-of-bag accuracy of the discriminator of every round, the first one first."""
        self._check_fitted()
        return np.asarray(self._summary["accuracies"], dtype=np.float64)

    @property
    def n_iter_(self) -> int:
        """Number of discriminators trained after the first one."""
        return len(self.accuracies_) - 1

    def density(self, X: Any) -> np.ndarray:
        """Estimated probability density.

        Numerical features contribute a density, categorical features and missing
        values a probability.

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
        """Log-density of each sample, computed in log space.

        ``-inf`` where the density is zero: a category that no training row has,
        a missing value in a feature without missing training values, or, with
        ``smoothing=0``, a category or missing value that no training row of its
        leaf had, in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-densities.
        """
        return self._predict_view(X, "log_density")[:, 0]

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

    def apply(self, X: Any) -> np.ndarray:
        """Leaf reached by every sample in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_estimators)
            Leaf indices, numbered per tree.
        """
        return self._predict_view(X, "leaves").astype(np.int64)

    def sample(self, n_samples: int = 1, random_state: Any = None) -> Any:
        """Generate synthetic rows.

        Parameters
        ----------
        n_samples : int, default=1
            Number of rows.
        random_state : int, numpy Generator or None, default=None
            Seed of the draws; ``None`` uses the estimator's ``random_state``, so
            repeated calls return the same rows unless a seed is given.

        Returns
        -------
        ndarray or DataFrame of shape (n_samples, n_columns)
            Rows with the training data's columns, in its format: a pandas or polars DataFrame
            (categorical columns with their categories), a dict of arrays for a
            mapping, a pyarrow Table for Arrow data, else a numpy array (object
            dtype when categories are labels). Missing values are NaN / ``None``.
        """
        self._check_fitted()
        n = operator.index(n_samples)
        if n < 0:
            raise ValueError(f"n_samples must be >= 0, got {n}")
        seed = _seed(self.random_state if random_state is None else random_state)
        n_jobs = int(self.n_jobs or -1)
        codes = self._model.sample(n, seed, n_jobs)
        return _rows_like(self._schema, codes)


def _rows_like(schema: Schema, codes: np.ndarray) -> Any:
    """Turn sampled core rows (category codes, NaN = missing) into the input format."""
    columns: dict[str, Any] = {}
    for j, info in enumerate(schema.features):
        values = codes[:, j]
        if info.kind == "categorical" and info.categories is not None:
            labels = np.empty(len(values), dtype=object)
            missing = np.isnan(values)
            labels[~missing] = [info.categories[int(c)] for c in values[~missing]]
            labels[missing] = None
            columns[info.source] = labels
        else:
            columns[info.source] = values
    kind = schema.input_kind
    if kind == "pandas":
        import pandas as pd  # only reached when pandas data was given

        frame = {}
        for info in schema.features:
            col = columns[info.source]
            if info.kind == "categorical" and info.categories is not None:
                col = pd.Categorical(col, categories=info.categories)
            frame[info.source] = col
        return pd.DataFrame(frame)
    if kind == "polars":
        import polars as pl  # only reached when polars data was given

        series = []
        for info in schema.features:
            col = columns[info.source]
            cats = info.categories
            if cats is not None and all(isinstance(c, str) for c in cats):
                series.append(pl.Series(info.source, col.tolist(), dtype=pl.Enum(cats)))
            elif col.dtype == object:
                series.append(pl.Series(info.source, col.tolist()))
            else:
                series.append(pl.Series(info.source, col))
        return pl.DataFrame(series)
    if kind == "mapping":
        return columns
    if kind == "arrow":
        import pyarrow as pa  # only reached when Arrow data was given

        return pa.table({k: v.tolist() if v.dtype == object else v for k, v in columns.items()})
    if any(v.dtype == object for v in columns.values()):
        return np.column_stack(list(columns.values())).astype(object)
    return codes
