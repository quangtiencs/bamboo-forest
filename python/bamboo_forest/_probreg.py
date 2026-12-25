"""Probabilistic regression."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import (
    BambooForestEstimator,
    LeavesMixin,
    QuantileMixin,
    ShapMixin,
    _seed,
    check_sample_weight,
)
from bamboo_forest._data import to_core_columns
from bamboo_forest._docs import document
from bamboo_forest._history import StopInfo, TrainingHistory

#: ``validation_fraction='auto'`` holds out 10% of the rows from this many rows on.
AUTO_VALIDATION_MIN_ROWS = 500


@document(
    "Probabilistic regression by natural gradient boosting (NGBoost, Duan et al. 2020).",
    overrides={
        "max_depth": ("int or None", "Depth of the base trees."),
        "n_estimators": ("int", "Maximum number of boosting iterations."),
        "early_stopping_rounds": (
            "int or None",
            "Stop when the validation negative log-likelihood has not improved for this "
            "many iterations. Used whenever validation data is available.",
        ),
        "validation_fraction": (
            "'auto', float or None",
            "Fraction of the training rows held out for early stopping when no "
            "``eval_set`` is given. ``'auto'``: 0.1 with at least "
            f"{AUTO_VALIDATION_MIN_ROWS} rows, else no hold-out. The scale parameters "
            "of a distribution overfit quickly, so early stopping matters more than "
            "for point regression.",
        ),
    },
    extra="""
    Notes
    -----
    The model predicts a full conditional distribution ``y | x ~ D(θ(x))``. Choose
    the distribution from the data: ``poisson`` / ``negative_binomial`` /
    ``zero_inflated_poisson`` / ``zero_inflated_negative_binomial`` for claim
    counts, ``gamma`` / ``lognormal`` / ``inverse_gaussian`` for severities and
    prices, ``lomax`` for heavy-tailed
    losses, ``weibull`` / ``loglogistic`` for durations, ``gumbel`` for extremes,
    ``tweedie`` for pure premiums (a point mass at zero plus a continuous
    part), ``hurdle_gamma`` / ``hurdle_lognormal`` when the zeros and the
    positive amounts have separate drivers (claim costs, healthcare spending),
    ``beta`` for rates, ``student_t`` / ``laplace`` / ``logistic`` for heavy tails,
    ``multivariate_normal`` / ``multivariate_student_t`` for several correlated
    outputs (a 2-D ``y``; the predicted covariance matrices come from
    ``predict_covariance``).
    Each iteration fits one multi-output tree to the natural gradients of all
    parameters, followed by a line search.
    """,
)
class ProbabilisticRegressor(QuantileMixin, LeavesMixin, ShapMixin, BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "regressor"
    _requires_y: ClassVar[bool] = True
    #: ``score`` is the mean log-likelihood, not R².
    _poor_score: ClassVar[bool] = True
    _kind: ClassVar[str] = "probreg"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_iter", "max_leaf_nodes": "max_leaves"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {
        "validation_fraction",
        "early_stopping",
    }

    def __init__(
        self,
        distribution: str = "normal",
        *,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        growth: str = "depthwise",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        max_depth: int | None = 3,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        l2_reg: float = 0.0,
        natural_gradient: bool = True,
        subsample: float = 1.0,
        max_bins: int | Mapping[Any, int] = 255,
        binning: str = "quantile",
        point_masses: bool = True,
        early_stopping_rounds: int | None = 50,
        validation_fraction: float | str | None = "auto",
        early_stopping: Callable[[StopInfo], int | None] | None = None,
        df: float = 3.0,
        tweedie_power: float = 1.5,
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
        self.distribution = distribution
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.growth = growth
        self.oblique = oblique
        self.oblique_space = oblique_space
        self.oblique_features = oblique_features
        self.oblique_projections = oblique_projections
        self.max_depth = max_depth
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.natural_gradient = natural_gradient
        self.subsample = subsample
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.early_stopping = early_stopping
        self.df = df
        self.tweedie_power = tweedie_power
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        eval_set: Any = None,
        *,
        censored: Any = None,
        y_upper: Any = None,
    ) -> ProbabilisticRegressor:
        """Fit the model.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), or str
            Targets (in the support of the distribution), or a column name of ``X``.
            2-D for the multivariate distributions.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.
        eval_set : tuple, optional
            ``(X_val, y_val)``, ``(X_val, y_val, censored_val)`` or
            ``(X_val, y_val, censored_val, y_upper_val)`` (``censored_val`` may be
            ``None``) for early stopping on the validation NLL.
        censored : array-like of bool, shape (n_samples,), optional
            Right-censoring indicator: ``True`` when the outcome is only known to
            exceed ``y`` (a patient still alive, a policy still open, a parcel not
            yet delivered at the end of observation). Censored rows contribute
            ``-log P(Y > y)`` to the likelihood. Continuous distributions only.
        y_upper : array-like of float, shape (n_samples,), optional
            Upper bounds for interval censoring: where ``y_upper > y`` the outcome
            is only known to lie in ``(y, y_upper]`` and the row contributes
            ``-log P(y < Y <= y_upper)``; rows with ``y_upper == y`` are exact.
            ``y_upper = inf`` is right censoring; ``y = -inf`` (or the lower
            bound of the support, such as 0 for durations) is left censoring (an
            event that happened before the first visit). Cannot be combined with
            ``censored``. Continuous distributions only.

        Returns
        -------
        self
        """
        columns, y = self._prepare_fit(X, y)
        y = np.asarray(y, dtype=np.float64)
        multivariate = str(self.distribution).startswith("multivariate_")
        if multivariate and y.ndim != 2:
            raise ValueError(f"{self.distribution} needs a 2-D y (n_samples, n_outputs)")
        if not multivariate and y.ndim != 1:
            raise ValueError(
                "a 2-D y needs distribution='multivariate_normal' or 'multivariate_student_t'"
            )
        if multivariate and (censored is not None or y_upper is not None):
            raise ValueError("censored targets need a univariate distribution")
        outputs = {"n_outputs": y.shape[1]} if multivariate else {}
        sample_weight = check_sample_weight(sample_weight, len(y))
        cens = _upper_bounds(y, censored, y_upper)
        eval_cens = None
        eval_data = None
        fraction = self.validation_fraction
        if fraction == "auto":
            fraction = 0.1 if len(y) >= AUTO_VALIDATION_MIN_ROWS else None
        elif isinstance(fraction, str):
            raise ValueError(
                f"validation_fraction must be 'auto', a float or None, got {fraction!r}"
            )
        if eval_set is None and fraction is not None:
            Xt, yt, Xv, yv, tr, va = self._split_validation(
                X, y, float(fraction), _seed(self.random_state)
            )
            columns, y = to_core_columns(Xt, self._schema), yt
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[tr]
            if cens is not None:
                cens, eval_cens = cens[tr], cens[va]
            eval_data = (to_core_columns(Xv, self._schema), np.asarray(yv, dtype=np.float64), None)
        elif eval_set is not None:
            Xv, yv = eval_set[0], eval_set[1]
            eval_data = (to_core_columns(Xv, self._schema), np.asarray(yv, dtype=np.float64), None)
            if len(eval_set) > 4:
                raise ValueError("eval_set must have 2 to 4 elements")
            extra_set = (*eval_set[2:], None, None)
            eval_cens = _upper_bounds(eval_data[1], extra_set[0], extra_set[1])
        # Early stopping applies whenever validation data exists.
        extra = {**outputs, **({} if eval_data is not None else {"early_stopping_rounds": None})}
        self._fit_core(columns, y, sample_weight, extra, eval_data, cens, eval_cens)
        return self

    @property
    def param_names_(self) -> list[str]:
        """Names of the distribution parameters returned by ``predict_params``."""
        self._check_fitted()
        return list(self._summary["param_names"])

    @property
    def n_outputs_(self) -> int:
        """Dimension of the outcome (columns of a 2-D ``y``)."""
        self._check_fitted()
        return int(self._summary.get("n_outputs", 1))

    @property
    def best_iteration_(self) -> int | None:
        """Iteration (0-based) whose trees the model keeps, or ``None``.

        The first eval metric's best iteration with ``early_stopping_rounds``,
        or the one an ``early_stopping`` function returned.
        """
        self._check_fitted()
        return self._summary.get("best_iteration")

    @property
    def evals_result_(self) -> dict[str, dict[str, np.ndarray]]:
        """Mean negative log-likelihood after each kept tree, by data set.

        ``{"train": {"nll": ...}, "validation": {"nll": ...}}`` (see
        :meth:`TrainingHistory.to_dict`).
        """
        return self.training_history_.to_dict()

    @property
    def training_history_(self) -> TrainingHistory:
        """Mean negative log-likelihood of the training and validation data after each kept tree.

        Trees the line search rejects are not recorded.
        """
        self._check_fitted()
        return TrainingHistory._from_summary(self._summary, type(self).__name__)

    def predict(self, X: Any) -> np.ndarray:
        """Conditional mean.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Means (2-D for a multivariate distribution).
        """
        return self._squeeze(self._predict_view(X, "predict"))

    def _squeeze(self, values: np.ndarray) -> np.ndarray:
        return values if self.n_outputs_ > 1 else values[:, 0]

    def predict_params(self, X: Any) -> dict[str, np.ndarray]:
        """Distribution parameters per sample.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        dict of str to ndarray of shape (n_samples,)
            Natural parameters, named as in ``param_names_``.
        """
        p = self._predict_view(X, "params")
        return {name: p[:, j] for j, name in enumerate(self.param_names_)}

    def predict_variance(self, X: Any) -> np.ndarray:
        """Conditional variance.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Variances (marginal variances for a multivariate distribution).
        """
        return self._squeeze(self._predict_view(X, "variance"))

    def predict_covariance(self, X: Any) -> np.ndarray:
        """Conditional covariance matrices.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs, n_outputs)
            Covariance matrices (``1 x 1`` for a univariate distribution).
        """
        k = self.n_outputs_
        return self._predict_view(X, "covariance").reshape(-1, k, k)

    def predict_cdf(self, X: Any, y: Any) -> np.ndarray:
        """Predicted probability ``P(Y <= y)`` for each sample.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like of shape (n_samples,) or float
            Thresholds, one per sample or shared.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cumulative probabilities.
        """
        n = len(self._columns(X)[0][2])
        y = np.ascontiguousarray(np.broadcast_to(np.asarray(y, dtype=np.float64), (n,)))
        return self._predict_view(X, "cdf", y)[:, 0]

    def log_likelihood(self, X: Any, y: Any) -> np.ndarray:
        """Log-likelihood of each observation under the predicted distribution.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Observed targets.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-likelihoods.
        """
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        return -self._predict_view(X, "nll", y)[:, 0]

    def crps(self, X: Any, y: Any) -> np.ndarray:
        """Continuous ranked probability score of each observation (lower is better).

        ``CRPS(F, y) = ∫ (F(x) - 1{x >= y})² dx`` compares the whole predicted
        distribution with the observation, in the units of ``y``; for a point
        forecast it reduces to the absolute error.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like of shape (n_samples,)
            Observed targets.

        Returns
        -------
        ndarray of shape (n_samples,)
            CRPS values.
        """
        y = np.ascontiguousarray(y, dtype=np.float64)
        return self._predict_view(X, "crps", y)[:, 0]

    def score(self, X: Any, y: Any) -> float:
        """Mean log-likelihood (higher is better).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like
            Observed targets.

        Returns
        -------
        float
            Mean log-likelihood.
        """
        return float(np.mean(self.log_likelihood(X, y)))


def _upper_bounds(y: np.ndarray, censored: Any, y_upper: Any) -> np.ndarray | None:
    """Censoring upper bounds for the core, ``None`` when nothing is censored.

    ``inf`` marks a right-censored row, ``upper == y`` an exact one.
    """
    n = len(y)
    if censored is not None and y_upper is not None:
        raise ValueError("pass either censored or y_upper, not both")
    if y_upper is not None:
        u = np.ascontiguousarray(y_upper, dtype=np.float64)
        if u.shape != (n,):
            raise ValueError(f"y_upper must have shape ({n},), got {u.shape}")
        if np.any(np.isnan(u)) or np.any(u < y):
            raise ValueError("y_upper must be >= y (and not NaN)")
        return u if np.any(u != y) else None
    if censored is None:
        return None
    c = np.asarray(censored)
    if c.shape != (n,):
        raise ValueError(f"censored must have shape ({n},), got {c.shape}")
    if c.dtype.kind not in "biu" or not np.isin(c, (0, 1)).all():
        raise ValueError("censored must be boolean (True = right-censored)")
    return np.where(c.astype(bool), np.inf, y) if c.any() else None
