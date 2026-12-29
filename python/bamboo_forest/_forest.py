"""Random forest estimators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import (
    BambooForestEstimator,
    LeavesMixin,
    QuantileMixin,
    ShapMixin,
    check_classification_target,
    check_sample_weight,
)
from bamboo_forest._docs import document
from bamboo_forest._metrics import accuracy_score, r2_score


class _BaseForest(LeavesMixin, ShapMixin, BambooForestEstimator):
    _kind: ClassVar[str] = "forest"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees", "max_leaf_nodes": "max_leaves"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {
        "min_impurity_decrease",
        "max_samples",
    }
    max_samples: int | float | None
    min_impurity_decrease: float

    def _core_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        """Core parameters that depend on the training data (``n`` rows)."""
        raise NotImplementedError

    def _forest_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        ms = self.max_samples
        if ms is None:
            frac = 1.0
        elif isinstance(ms, (int, np.integer)) and not isinstance(ms, bool):
            frac = min(1.0, int(ms) / n)
        else:
            frac = float(ms)
        return {
            "max_samples": frac,
            "min_gain": float(self.min_impurity_decrease) * total_weight,
        }

    @property
    def oob_score_(self) -> float:
        """Out-of-bag accuracy (classifier) or R² (regressor, averaged over targets).

        Needs ``oob_score=True``.
        """
        self._check_fitted()
        if self._summary.get("oob_score") is None:
            raise AttributeError(
                "oob_score_ is only available with oob_score=True and bootstrap=True"
            )
        return float(self._summary["oob_score"])


@document(
    "A random forest classifier (Breiman 2001) on histogram trees.",
    overrides={
        "honest": (
            "bool or None",
            "Honest trees (Wager & Athey 2018): leaf values are estimated on rows held out "
            "from structure learning. ``None`` (default): honest leaves, except in "
            "distributed fits, which cannot hold rows out and grow adaptive leaves.",
        ),
    },
    extra="""
    Notes
    -----
    Trees are grown on one-hot targets with the Newton / variance criterion, which
    equals the Gini impurity decrease; leaves store class frequencies and
    ``predict_proba`` averages them. Unlike scikit-learn, the class frequencies
    of a leaf come by default from rows that did not choose the splits
    (``honest_fraction`` = 20% of each tree's rows): fully grown trees otherwise
    vote 0 or 1, and the held-out frequencies rank and calibrate better (on the
    TabArena-Lite datasets, 5.8% less ``1 - AUC`` and 34% less multiclass log
    loss). ``honest=False`` restores scikit-learn's leaves.
    """,
)
class RandomForestClassifier(_BaseForest):
    _estimator_type: ClassVar[str | None] = "classifier"
    _requires_y: ClassVar[bool] = True

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = "sqrt",
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        max_samples: int | float | None = None,
        splitter: str = "best",
        growth: str = "depthwise",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        honest: bool | None = None,
        honest_fraction: float = 0.2,
        max_bins: int | Mapping[Any, int] = 255,
        binning: str = "quantile",
        point_masses: bool = True,
        interaction_constraints: Any = None,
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
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.max_samples = max_samples
        self.splitter = splitter
        self.growth = growth
        self.oblique = oblique
        self.oblique_space = oblique_space
        self.oblique_features = oblique_features
        self.oblique_projections = oblique_projections
        self.honest = honest
        self.honest_fraction = honest_fraction
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> RandomForestClassifier:
        """Fit the forest.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or str
            Class labels, or the name of the label column in ``X``.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.

        Returns
        -------
        self
        """
        columns, y = self._prepare_fit(X, y)
        check_classification_target(y)
        sample_weight = check_sample_weight(sample_weight, len(y))
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError(
                "classification needs samples of at least 2 classes in the data, but the "
                "data contains only one class"
            )
        n = len(codes)
        total = n if sample_weight is None else float(sample_weight.sum())
        extra = self._core_extra(n, total)
        self._fit_core(columns, codes.astype(np.float64), sample_weight, extra)
        return self

    def _core_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        return {
            "task": "classification",
            "n_outputs": len(self.classes_),
            **self._forest_extra(n, total_weight),
        }

    @property
    def n_classes_(self) -> int:
        """Number of classes."""
        return len(self.classes_)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities (mean of the trees' leaf class frequencies).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities, columns ordered as ``classes_``.
        """
        return self._predict_view(X, "predict")

    def predict(self, X: Any) -> np.ndarray:
        """Most probable class.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels.
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        """Accuracy on ``(X, y)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like
            True labels.

        Returns
        -------
        float
            Accuracy.
        """
        return accuracy_score(np.asarray(y), self.predict(X))

    def _extra_state(self) -> dict[str, Any]:
        return {"classes": self.classes_.tolist()}

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        self.classes_ = np.asarray(state["classes"])


@document(
    "A random forest regressor (Breiman 2001) on histogram trees; supports multi-output targets."
)
class RandomForestRegressor(QuantileMixin, _BaseForest):
    _estimator_type: ClassVar[str | None] = "regressor"
    _requires_y: ClassVar[bool] = True

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        store_leaf_targets: bool = False,
        max_samples: int | float | None = None,
        splitter: str = "best",
        growth: str = "depthwise",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        honest: bool = False,
        honest_fraction: float = 0.2,
        max_bins: int | Mapping[Any, int] = 255,
        binning: str = "quantile",
        point_masses: bool = True,
        monotone_constraints: Any = None,
        interaction_constraints: Any = None,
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
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.store_leaf_targets = store_leaf_targets
        self.max_samples = max_samples
        self.splitter = splitter
        self.growth = growth
        self.oblique = oblique
        self.oblique_space = oblique_space
        self.oblique_features = oblique_features
        self.oblique_projections = oblique_projections
        self.honest = honest
        self.honest_fraction = honest_fraction
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> RandomForestRegressor:
        """Fit the forest.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), or str
            Targets, or the name of the target column in ``X``.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.

        Returns
        -------
        self
        """
        columns, y = self._prepare_fit(X, y)
        y = np.asarray(y, dtype=np.float64)
        self._single_output = y.ndim == 1
        y2 = y.reshape(len(y), -1)
        n = len(y2)
        self._n_targets = y2.shape[1]
        sample_weight = check_sample_weight(sample_weight, n)
        total = n if sample_weight is None else float(sample_weight.sum())
        self._fit_core(columns, y2, sample_weight, self._core_extra(n, total))
        return self

    def _core_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        return {
            "task": "regression",
            "n_outputs": self._n_targets,
            **self._forest_extra(n, total_weight),
        }

    def predict(self, X: Any) -> np.ndarray:
        """Mean prediction of the trees.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predictions.
        """
        out = self._predict_view(X, "predict")
        return out[:, 0] if self._single_output else out

    def score(self, X: Any, y: Any) -> float:
        """Coefficient of determination R² on ``(X, y)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like
            True targets.

        Returns
        -------
        float
            R².
        """
        return r2_score(np.asarray(y, dtype=np.float64), self.predict(X))

    def _extra_state(self) -> dict[str, Any]:
        return {"single_output": self._single_output}

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        self._single_output = bool(state["single_output"])
