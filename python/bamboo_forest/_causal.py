"""Causal forests: heterogeneous treatment effects."""

from __future__ import annotations

from collections.abc import Mapping
from statistics import NormalDist
from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._data import column_as_array
from bamboo_forest._docs import document

_SHARED = {
    "n_estimators": (
        "int",
        "Number of trees (rounded up to a multiple of ``ci_group_size``).",
    ),
    "max_features": (
        "{'sqrt', 'log2', 'all'}, int, float or None",
        "Candidate features per node: a rule, a count, or a fraction. ``None`` = all.",
    ),
    "sample_fraction": (
        "float",
        "Fraction of rows drawn without replacement for each tree.",
    ),
    "honest": (
        "bool",
        "Honest trees: one part of each tree's rows chooses the splits, the other "
        "fills the leaves (leaves that none of it reaches are pruned).",
    ),
    "honest_fraction": (
        "float",
        "Share of each tree's rows that chooses the splits when ``honest``, in (0, 1).",
    ),
}


@document(
    "Causal forest: heterogeneous treatment effects with confidence intervals.",
    overrides={
        **_SHARED,
        "min_samples_leaf": (
            "int",
            "Minimum number of rows of a child with a treatment above the node's mean "
            "treatment, and as many below it (treated and control rows for a binary "
            "treatment).",
        ),
        "sample_fraction": (
            "float",
            "Fraction of rows drawn without replacement for each tree; at most 0.5 "
            "when ``ci_group_size > 1``.",
        ),
        "alpha": (
            "float",
            "Each child keeps at least this share of the node's treatment variation "
            "``Σ (W̃ - W̄)²``, in ``[0, 0.25)``.",
        ),
        "imbalance_penalty": (
            "float",
            "Penalty on unbalanced splits: ``imbalance_penalty * (1/size_left + "
            "1/size_right)`` is subtracted from the gain (sizes in treatment variation).",
        ),
        "ci_group_size": (
            "int",
            "Trees per half-sample (little bags). Variance estimates need at least 2.",
        ),
    },
    extra="""
    Notes
    -----
    Causal forests (Wager & Athey, JASA 2018) as generalized random forests (Athey,
    Tibshirani & Wager, Annals of Statistics 2019). The effect of a treatment ``W``
    (binary or continuous) on an outcome ``Y`` at ``x`` is
    ``τ(x) = E[Y(1) - Y(0) | X = x]``, assuming no unmeasured confounding.

    The outcome and the treatment are first centred on their conditional means
    ``m(x) = E[Y | X]`` and ``e(x) = E[W | X]`` (Robinson's residuals), estimated out of
    bag by regression forests unless ``y_hat`` / ``treatment_hat`` are given. The
    effect at ``x`` is then the slope of the residualized outcome on the residualized
    treatment, weighted by how often each training row shares a leaf with ``x``. Splits
    maximize the heterogeneity of that slope between the children (the gradient
    criterion of generalized random forests), and trees are honest: the rows that fill a
    leaf did not choose its splits. Trees grown in groups on half-samples give
    variance estimates for confidence intervals; :meth:`average_treatment_effect`
    gives doubly robust average effects.

    Pass a binary treatment as 0/1. See :doc:`/algorithms/causal`.
    """,
)
class CausalForest(BambooForestEstimator):
    _kind: ClassVar[str] = "causal"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _requires_y: ClassVar[bool] = True

    def __init__(
        self,
        n_estimators: int = 2000,
        *,
        min_samples_leaf: int = 5,
        max_features: str | int | float | None = None,
        sample_fraction: float = 0.5,
        honest: bool = True,
        honest_fraction: float = 0.5,
        alpha: float = 0.05,
        imbalance_penalty: float = 0.0,
        ci_group_size: int = 2,
        max_bins: int | Mapping[Any, int] = 255,
        categorical_features: Any = "auto",
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.sample_fraction = sample_fraction
        self.honest = honest
        self.honest_fraction = honest_fraction
        self.alpha = alpha
        self.imbalance_penalty = imbalance_penalty
        self.ci_group_size = ci_group_size
        self.max_bins = max_bins
        self.categorical_features = categorical_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(
        self,
        X: Any,
        y: Any,
        treatment: Any,
        *,
        y_hat: Any = None,
        treatment_hat: Any = None,
        sample_weight: Any = None,
    ) -> CausalForest:
        """Fit on outcomes and treatments.

        Parameters
        ----------
        X : array-like or DataFrame
            Covariates: numerical and categorical columns, missing values allowed.
        y : array-like of shape (n_samples,) or str
            Outcomes, or the name of the column of ``X`` holding them.
        treatment : array-like of shape (n_samples,) or str
            Treatments: 0/1 (or bool) for a binary treatment, any real values for a
            continuous one; or the name of the column of ``X`` holding them (not a
            feature then).
        y_hat : array-like of shape (n_samples,), optional
            Estimates of ``E[y | X]`` for the training rows, ideally out of fold.
            Estimated out of bag by a regression forest when not given.
        treatment_hat : array-like of shape (n_samples,), optional
            Estimates of ``E[treatment | X]`` (propensity scores for a binary
            treatment), e.g. known randomization probabilities. Estimated out of bag
            when not given.
        sample_weight : array-like of shape (n_samples,), optional
            Row weights.

        Returns
        -------
        self
        """
        exclude: tuple[str, ...] = ()
        if isinstance(treatment, str):
            exclude = (treatment,)
            treatment = column_as_array(X, treatment)
        columns, y = self._prepare_fit(X, y, exclude)
        n = len(y)
        y = _vector(y, n, "y")
        w = _vector(treatment, n, "treatment")
        hats = [
            np.full(n, np.nan) if h is None else _vector(h, n, name)
            for h, name in ((y_hat, "y_hat"), (treatment_hat, "treatment_hat"))
        ]
        given = y_hat is not None or treatment_hat is not None
        target = np.column_stack([y, w, *hats] if given else [y, w])
        self._fit_core(columns, target, sample_weight)
        return self

    def predict(self, X: Any, return_std: bool = False) -> Any:
        """Conditional average treatment effects ``τ(x)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.
        return_std : bool, default=False
            Also return the standard error of every estimate (little bags; needs
            ``ci_group_size >= 2``).

        Returns
        -------
        ndarray of shape (n_samples,), or a tuple of two
            Effects, and their standard errors with ``return_std``.
        """
        if not return_std:
            return self._predict_view(X, "predict")[:, 0]
        out = self._predict_view(X, "variance")
        return out[:, 0], np.sqrt(out[:, 1])

    def predict_interval(self, X: Any, confidence: float = 0.95) -> np.ndarray:
        """Compute normal confidence intervals of the effects.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.
        confidence : float, default=0.95
            Coverage of each interval, in (0, 1).

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Lower and upper bounds.
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")
        tau, std = self.predict(X, return_std=True)
        z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
        return np.column_stack([tau - z * std, tau + z * std])

    def average_treatment_effect(self, target: str = "all") -> tuple[float, float]:
        """Doubly robust average treatment effect of a binary treatment.

        Augmented inverse-propensity weighting with the out-of-bag effects and the
        nuisance estimates of the training rows.

        Parameters
        ----------
        target : {'all', 'treated', 'control', 'overlap'}, default='all'
            Population: every row, the treated rows, the control rows, or every row
            weighted by ``e(x)(1 - e(x))`` (the rows whose treatment is least
            predictable; robust to propensities near 0 or 1).

        Returns
        -------
        tuple of float
            The estimate and its standard error.
        """
        self._check_fitted()
        estimate, std_error = self._model.average_effect(target)
        return float(estimate), float(std_error)

    def apply(self, X: Any) -> np.ndarray:
        """Leaf reached by every sample in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Samples.

        Returns
        -------
        ndarray of shape (n_samples, n_estimators)
            Leaf indices.
        """
        return self._predict_view(X, "leaves").astype(np.int64)

    @property
    def oob_prediction_(self) -> np.ndarray:
        """Out-of-bag treatment effects of the training rows (NaN for a row every tree used)."""
        self._check_fitted()
        return np.asarray(self._model.fitted("oob_effect"))

    @property
    def y_hat_(self) -> np.ndarray:
        """Estimates of ``E[y | X]`` of the training rows (given or out of bag)."""
        self._check_fitted()
        return np.asarray(self._model.fitted("outcome_hat"))

    @property
    def treatment_hat_(self) -> np.ndarray:
        """Estimates of ``E[treatment | X]`` of the training rows (given or out of bag)."""
        self._check_fitted()
        return np.asarray(self._model.fitted("treatment_hat"))


def _vector(values: Any, n: int, name: str) -> np.ndarray:
    """Return ``values`` as a finite 1-D float array of ``n`` values."""
    v = np.asarray(values)
    if v.dtype == bool:
        v = v.astype(np.float64)
    try:
        v = v.astype(np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be numeric") from e
    if v.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite")
    return v
