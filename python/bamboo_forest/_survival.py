"""Survival forests: conditional survival curves from right-censored durations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from bamboo_forest import _core
from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._causal import _SHARED
from bamboo_forest._data import column_as_array
from bamboo_forest._docs import document


@document(
    "Survival forest: conditional survival curves from right-censored durations.",
    overrides={
        **_SHARED,
        "min_samples_leaf": ("int", "Minimum number of rows in a child."),
        "alpha": (
            "float",
            "Each child keeps at least this share of the node's rows and of its events "
            "(and at least one event), in ``[0, 0.25)``.",
        ),
        "prediction_type": (
            "{'kaplan-meier', 'nelson-aalen'}",
            "Curve estimator on the rows weighted by the forest: the product-limit "
            "estimate, or ``exp(-H)`` with the Nelson-Aalen cumulative hazard ``H``.",
        ),
    },
    extra="""
    Notes
    -----
    Splits maximize the log-rank statistic between the children (random survival
    forests, Ishwaran, Kogalur, Blackstone & Lauer, Annals of Applied Statistics 2008),
    on trees grown like those of generalized random forests (Athey, Tibshirani & Wager,
    Annals of Statistics 2019): subsamples without replacement and honest leaves. The
    curve at ``x`` is the Kaplan-Meier (or Nelson-Aalen) estimate of the training rows
    weighted by how often they share a leaf with ``x``. Censoring is assumed
    independent of the duration given the features.

    :meth:`predict` returns the restricted mean survival time (the area under the
    curve up to the last training event time), so that higher means longer survival;
    :meth:`score` is Harrell's concordance index. See :doc:`/algorithms/survival`.
    """,
)
class SurvivalForest(BambooForestEstimator):
    _kind: ClassVar[str] = "survival"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _requires_y: ClassVar[bool] = True

    def __init__(
        self,
        n_estimators: int = 1000,
        *,
        min_samples_leaf: int = 5,
        max_features: str | int | float | None = "sqrt",
        sample_fraction: float = 0.5,
        honest: bool = True,
        honest_fraction: float = 0.5,
        alpha: float = 0.05,
        prediction_type: str = "kaplan-meier",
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
        self.prediction_type = prediction_type
        self.max_bins = max_bins
        self.categorical_features = categorical_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(
        self, X: Any, y: Any, censored: Any = None, sample_weight: Any = None
    ) -> SurvivalForest:
        """Fit on durations, some of them right-censored.

        Parameters
        ----------
        X : array-like or DataFrame
            Features: numerical and categorical columns, missing values allowed.
        y : array-like of shape (n_samples,) or str
            Durations (non-negative): the time of the event, or of the end of
            follow-up for a censored row. Or the name of the column of ``X``
            holding them.
        censored : array-like of bool, shape (n_samples,), or str, optional
            ``True`` where the event was not observed (right-censored), or the name
            of the column of ``X`` holding these flags (not a feature then).
            ``None``: every event was observed.
        sample_weight : array-like of shape (n_samples,), optional
            Row weights, used by the curves (splits count rows).

        Returns
        -------
        self
        """
        exclude: tuple[str, ...] = ()
        if isinstance(censored, str):
            exclude = (censored,)
            censored = column_as_array(X, censored)
        columns, y = self._prepare_fit(X, y, exclude)
        y = _durations(y)
        upper = np.where(_censoring(censored, len(y)), np.inf, y)
        self._fit_core(columns, y, sample_weight, y_upper=upper)
        return self

    @property
    def unique_times_(self) -> np.ndarray:
        """Distinct event times of the training rows, increasing."""
        self._check_fitted()
        return np.asarray(self._summary["unique_times"], dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Restricted mean survival time up to the last training event time.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.

        Returns
        -------
        ndarray of shape (n_samples,)
            Areas under the survival curves.
        """
        return self._predict_view(X, "predict")[:, 0]

    def predict_survival(self, X: Any, times: Any = None) -> np.ndarray:
        """Survival probabilities ``P(T > t | x)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.
        times : array-like of shape (n_times,), optional
            Times at which to evaluate the curves (step functions, 1 before the first
            event time). ``None`` uses :attr:`unique_times_`.

        Returns
        -------
        ndarray of shape (n_samples, n_times)
            Survival probabilities.
        """
        return self._curves(X, "survival", times)

    def predict_cumulative_hazard(self, X: Any, times: Any = None) -> np.ndarray:
        """Cumulative hazards ``-ln P(T > t | x)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Query points.
        times : array-like of shape (n_times,), optional
            Times at which to evaluate them. ``None`` uses :attr:`unique_times_`.

        Returns
        -------
        ndarray of shape (n_samples, n_times)
            Cumulative hazards (``inf`` where the survival estimate reaches 0).
        """
        return self._curves(X, "cumulative_hazard", times)

    def _curves(self, X: Any, view: str, times: Any) -> np.ndarray:
        grid = None
        if times is not None:
            grid = np.ascontiguousarray(times, dtype=np.float64)
            if grid.ndim != 1:
                raise ValueError("times must be 1-D")
        return self._predict_view(X, view, grid)

    def score(self, X: Any, y: Any, censored: Any = None) -> float:
        """Harrell's concordance index of :meth:`predict` on ``(y, censored)``.

        Parameters
        ----------
        X : array-like or DataFrame
            Features.
        y : array-like of shape (n_samples,)
            Durations.
        censored : array-like of bool, shape (n_samples,), optional
            ``True`` where the event was not observed.

        Returns
        -------
        float
            Share of comparable pairs ordered correctly (0.5 = random order).
        """
        y = _durations(y)
        events = ~_censoring(censored, len(y))
        return concordance_index(y, -self.predict(X), events)

    def apply(self, X: Any) -> np.ndarray:
        """Leaf reached by every sample in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Samples.

        Returns
        -------
        ndarray of shape (n_samples, n_trees)
            Leaf indices.
        """
        return self._predict_view(X, "leaves").astype(np.int64)


def concordance_index(y: Any, risk: Any, event: Any = None) -> float:
    """Harrell's concordance index of right-censored durations.

    Among the pairs whose order is known (the shorter duration ends in an event; a
    censored duration tied with an event counts as longer), the share where the row
    that failed first has the higher risk score, ties in risk counting one half.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Durations.
    risk : array-like of shape (n_samples,)
        Risk scores: higher means a shorter expected duration (e.g. minus a
        predicted survival time).
    event : array-like of bool, shape (n_samples,), optional
        ``True`` where the event was observed. ``None``: every event was observed.

    Returns
    -------
    float
        The index, in [0, 1] (NaN without a comparable pair).

    Examples
    --------
    >>> from bamboo_forest import concordance_index
    >>> concordance_index([1.0, 2.0, 3.0], risk=[3.0, 2.0, 1.0])
    1.0
    """
    d = np.ascontiguousarray(y, dtype=np.float64)
    r = np.ascontiguousarray(risk, dtype=np.float64)
    n = len(d)
    e = np.ones(n) if event is None else np.ascontiguousarray(event, dtype=np.float64)
    if d.ndim != 1 or r.shape != d.shape or e.shape != d.shape:
        raise ValueError("y, risk and event must be 1-D with one value per row")
    return float(_core.concordance_index(d, e, r))


def _durations(y: Any) -> np.ndarray:
    d = np.asarray(y, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError("y must be 1-D")
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("durations must be finite and non-negative")
    return np.ascontiguousarray(d)


def _censoring(censored: Any, n: int) -> np.ndarray:
    if censored is None:
        return np.zeros(n, dtype=bool)
    c = np.asarray(censored)
    if c.shape != (n,):
        raise ValueError(f"censored must have shape ({n},), got {c.shape}")
    if c.dtype.kind not in "biu" or not np.isin(c, (0, 1)).all():
        raise ValueError("censored must be boolean (True = right-censored)")
    return c.astype(bool)
