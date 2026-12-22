"""Bamboo Probabilistic Regression."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from bamboo._base import (
    BambooEstimator,
    LeavesMixin,
    ShapMixin,
    _seed,
    check_sample_weight,
)
from bamboo._data import to_core_columns
from bamboo._docs import document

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
    ``zero_inflated_poisson`` for claim counts, ``gamma`` / ``lognormal`` for
    severities and prices, ``weibull`` / ``loglogistic`` for durations, ``beta`` for
    rates, ``student_t`` / ``laplace`` / ``logistic`` for heavy tails.
    Each iteration fits one multi-output tree to the natural gradients of all
    parameters, followed by a line search.
    """,
)
class ProbabilisticRegressor(LeavesMixin, ShapMixin, BambooEstimator):
    _estimator_type: ClassVar[str | None] = "regressor"
    _requires_y: ClassVar[bool] = True
    #: ``score`` is the mean log-likelihood, not R².
    _poor_score: ClassVar[bool] = True
    _kind: ClassVar[str] = "probreg"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_iter", "max_leaf_nodes": "max_leaves"}
    _python_only: ClassVar[frozenset[str]] = BambooEstimator._python_only | {"validation_fraction"}

    def __init__(
        self,
        distribution: str = "normal",
        *,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        growth: str = "depthwise",
        max_depth: int | None = 3,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        l2_reg: float = 0.0,
        natural_gradient: bool = True,
        subsample: float = 1.0,
        max_bins: int = 255,
        binning: str = "quantile",
        early_stopping_rounds: int | None = 50,
        validation_fraction: float | str | None = "auto",
        df: float = 3.0,
        monotone_constraints: Any = None,
        interaction_constraints: Any = None,
        categorical_features: Any = "auto",
        text_features: Any = None,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.distribution = distribution
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.growth = growth
        self.max_depth = max_depth
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.natural_gradient = natural_gradient
        self.subsample = subsample
        self.max_bins = max_bins
        self.binning = binning
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.df = df
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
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
    ) -> ProbabilisticRegressor:
        """Fit the model.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or str
            Targets (in the support of the distribution), or a column name of ``X``.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.
        eval_set : tuple, optional
            ``(X_val, y_val)`` or ``(X_val, y_val, censored_val)`` for early
            stopping on the validation NLL.
        censored : array-like of bool, shape (n_samples,), optional
            Right-censoring indicator: ``True`` when the outcome is only known to
            exceed ``y`` (a patient still alive, a policy still open, a parcel not
            yet delivered at the end of observation). Censored rows contribute
            ``-log P(Y > y)`` to the likelihood. Continuous distributions only.

        Returns
        -------
        self
        """
        columns, y = self._prepare_fit(X, y)
        y = np.asarray(y, dtype=np.float64)
        sample_weight = check_sample_weight(sample_weight, len(y))
        cens = _censoring(censored, len(y))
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
            if len(eval_set) > 2:
                eval_cens = _censoring(eval_set[2], len(eval_data[1]))
        # Early stopping applies whenever validation data exists.
        extra = None if eval_data is not None else {"early_stopping_rounds": None}
        self._fit_core(columns, y, sample_weight, extra, eval_data, cens, eval_cens)
        return self

    @property
    def param_names_(self) -> list[str]:
        """Names of the distribution parameters returned by ``predict_params``."""
        self._check_fitted()
        return list(self._summary["param_names"])

    @property
    def best_iteration_(self) -> int | None:
        """Best iteration on the validation set, when early stopping ran."""
        self._check_fitted()
        return self._summary.get("best_iteration")

    def predict(self, X: Any) -> np.ndarray:
        """Conditional mean.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Means.
        """
        return self._predict_view(X, "predict")[:, 0]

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
        ndarray of shape (n_samples,)
            Variances.
        """
        return self._predict_view(X, "variance")[:, 0]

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

    def predict_quantiles(self, X: Any, q: Any) -> np.ndarray:
        """Quantiles of the predicted distributions.

        For count distributions the quantile is the smallest integer ``k`` with
        ``P(Y <= k) >= q``.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        q : float or array-like of float in [0, 1]
            Quantile level(s).

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, len(q))
            One column per level (a 1-D array for a scalar ``q``).
        """
        levels = np.asarray(q, dtype=np.float64)
        if np.any((levels < 0) | (levels > 1)) or np.any(np.isnan(levels)):
            raise ValueError("quantile levels must be in [0, 1]")
        n = len(self._columns(X)[0][2])
        cols = [
            self._predict_view(X, "quantile", np.full(n, level))[:, 0] for level in levels.ravel()
        ]
        return cols[0] if levels.ndim == 0 else np.column_stack(cols)

    def predict_interval(self, X: Any, coverage: float = 0.9) -> np.ndarray:
        """Central prediction interval of the predicted distributions.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        coverage : float, default=0.9
            Probability mass inside the interval, in (0, 1).

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Lower and upper bounds (quantiles ``(1 - coverage) / 2`` and
            ``(1 + coverage) / 2``).
        """
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be in (0, 1)")
        return self.predict_quantiles(X, [(1 - coverage) / 2, (1 + coverage) / 2])

    def log_likelihood(self, X: Any, y: Any) -> np.ndarray:
        """Log-likelihood of each observation under the predicted distribution.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like of shape (n_samples,)
            Observed targets.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-likelihoods.
        """
        y = np.ascontiguousarray(y, dtype=np.float64)
        return -self._predict_view(X, "nll", y)[:, 0]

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


def _censoring(censored: Any, n: int) -> np.ndarray | None:
    """Validate a right-censoring indicator; ``None`` when nothing is censored."""
    if censored is None:
        return None
    c = np.asarray(censored)
    if c.shape != (n,):
        raise ValueError(f"censored must have shape ({n},), got {c.shape}")
    if c.dtype.kind not in "biu" or not np.isin(c, (0, 1)).all():
        raise ValueError("censored must be boolean (True = right-censored)")
    return c.astype(np.float64) if c.any() else None
