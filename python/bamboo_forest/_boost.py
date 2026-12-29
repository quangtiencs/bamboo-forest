"""Gradient boosting estimators (CatBoost-like defaults)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from bamboo_forest import _core
from bamboo_forest._base import (
    BambooForestEstimator,
    LeavesMixin,
    ShapMixin,
    _seed,
    check_classification_target,
    check_sample_weight,
)
from bamboo_forest._data import CoreColumn, column_as_array, take_rows, to_core_columns
from bamboo_forest._docs import document
from bamboo_forest._history import StopInfo, TrainingHistory
from bamboo_forest._metrics import accuracy_score, r2_score

_LOSS_OVERRIDE_REG = (
    "{'squared_error', 'absolute_error', 'huber', 'quantile', 'poisson', 'gamma', 'tweedie', "
    "'cross_entropy'}",
    "Training loss. Count / positive targets use a log link (``poisson``, ``gamma``, "
    "``tweedie``); ``cross_entropy`` fits probabilities or rates in ``[0, 1]`` (logit link, "
    "predictions in ``(0, 1)``).",
)
_LOSS_OVERRIDE_CLF = ("{'log_loss'}", "Training loss: binary or multinomial cross-entropy.")


_N_ESTIMATORS_AUTO = (
    "int or 'auto'",
    "Number of boosting iterations (trees). ``'auto'`` chooses it from the data: "
    "boosting stops early on ``eval_set`` (or ``validation_fraction``) and keeps the "
    "best iteration; without validation data it stops early on 10% of the rows "
    "held out (stratified by class), then refits on every row with 1.1 times the "
    "best number of trees. At most 5000 trees; below 200 rows, 500. The patience "
    "is ``early_stopping_rounds`` (default 100); an ``early_stopping`` function "
    "runs on the held-out rows. ``n_trees_`` gives the number grown. See "
    ":doc:`/algorithms/defaults`.",
)


class _BaseBoost(LeavesMixin, ShapMixin, BambooForestEstimator):
    _kind: ClassVar[str] = "boost"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_iter", "max_leaf_nodes": "max_leaves"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {
        "validation_fraction",
        "alpha",
        "tweedie_power",
        "early_stopping",
    }
    loss: str
    alpha: float
    tweedie_power: float
    validation_fraction: float | None
    early_stopping_rounds: int | None
    n_estimators: int | str
    random_state: Any

    def _loss_param(self) -> float | None:
        loss = self.loss
        if loss in ("quantile", "huber"):
            return float(self.alpha)
        if loss == "tweedie":
            return float(self.tweedie_power)
        return None

    def _boost_fit(self, X: Any, y: Any, sample_weight: Any, eval_set: Any, encode_y: Any) -> None:
        columns, y = self._prepare_fit(X, y)
        sample_weight = check_sample_weight(sample_weight, len(y))
        y = encode_y(np.asarray(y), fitting=True)
        eval_data: tuple[list[CoreColumn], np.ndarray, np.ndarray | None] | None = None
        if eval_set is None and self.validation_fraction is not None:
            seed = _seed(self.random_state)
            Xt, yt, Xv, yv, tr, _ = self._split_validation(X, y, self.validation_fraction, seed)
            columns = to_core_columns(Xt, self._schema)
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[tr]
            y = yt
            eval_data = (to_core_columns(Xv, self._schema), np.asarray(yv, dtype=np.float64), None)
        elif eval_set is not None:
            if not isinstance(eval_set, (tuple, list)) or len(eval_set) not in (2, 3):
                raise ValueError(
                    "eval_set must be (X_val, y_val) or (X_val, y_val, sample_weight_val)"
                )
            Xv, yv = eval_set[0], eval_set[1]
            yv = encode_y(np.asarray(yv), fitting=False)
            wv = None if len(eval_set) == 2 else check_sample_weight(eval_set[2], len(yv))
            eval_data = (to_core_columns(Xv, self._schema), np.asarray(yv, dtype=np.float64), wv)
        if (
            self.early_stopping_rounds is not None
            and eval_data is None
            and self.n_estimators != "auto"
        ):
            raise ValueError(
                "early_stopping_rounds needs eval_set, validation_fraction or n_estimators='auto'"
            )
        extra = self._core_extra(len(y), 0.0)
        self._fit_core(columns, np.asarray(y, dtype=np.float64), sample_weight, extra, eval_data)

    def _core_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        """Core parameters that depend on the training data (``n`` rows)."""
        return {"loss_param": self._loss_param(), **self._extra_core()}

    def _extra_core(self) -> dict[str, Any]:
        return {}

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
        """Loss and eval metrics after each iteration, by data set then metric name.

        ``{"train": {"log_loss": ...}, "validation": {"log_loss": ...,
        "auc": ...}}`` (see :meth:`TrainingHistory.to_dict`): the loss on both
        sets, then every ``eval_metric`` on the validation set.
        """
        return self.training_history_.to_dict()

    @property
    def training_history_(self) -> TrainingHistory:
        """Loss on the training and validation data and eval metrics after each iteration."""
        self._check_fitted()
        return TrainingHistory._from_summary(self._summary, type(self).__name__)


@document(
    "Gradient boosting regressor.",
    overrides={"loss": _LOSS_OVERRIDE_REG, "n_estimators": _N_ESTIMATORS_AUTO},
    extra="""
    Notes
    -----
    Defaults follow CatBoost: symmetric (oblivious) trees of depth 6, L2 leaf
    regularisation 3, 254 quantile bins, 80% row subsampling. The number of
    trees is chosen from the data (``n_estimators='auto'``).
    """,
)
class BoostRegressor(_BaseBoost):
    _estimator_type: ClassVar[str | None] = "regressor"
    _requires_y: ClassVar[bool] = True
    _n_outputs: int = 1

    def __init__(
        self,
        loss: str = "squared_error",
        *,
        n_estimators: int | str = "auto",
        learning_rate: float = 0.08,
        growth: str = "oblivious",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        max_depth: int | None = 6,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        min_child_weight: float = 0.0,
        l2_reg: float = 3.0,
        l1_reg: float = 0.0,
        min_gain: float = 0.0,
        subsample: float = 0.8,
        sampling: str = "uniform",
        max_features: str | int | float | None = None,
        max_bins: int | Mapping[Any, int] = 254,
        binning: str = "quantile",
        point_masses: bool = True,
        max_cat_onehot: int = 4,
        cat_smooth: float = 10.0,
        early_stopping_rounds: int | None = None,
        validation_fraction: float | None = None,
        eval_metric: str | Sequence[str] | None = None,
        tolerance: float | Sequence[float] = 0.0,
        early_stopping_rule: str = "first",
        early_stopping: Callable[[StopInfo], int | None] | None = None,
        alpha: float = 0.9,
        leaf_refit: bool = True,
        tweedie_power: float = 1.5,
        cat_encoding: str = "auto",
        cat_prior_weight: float = 1.0,
        cat_priors: Sequence[float] | None = None,
        cat_counter: bool = False,
        cat_combinations: int | str = "auto",
        random_strength: float = 0.0,
        boosting_type: str = "plain",
        n_permutations: int = 4,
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
        self.loss = loss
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
        self.min_child_weight = min_child_weight
        self.l2_reg = l2_reg
        self.l1_reg = l1_reg
        self.min_gain = min_gain
        self.subsample = subsample
        self.sampling = sampling
        self.max_features = max_features
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.max_cat_onehot = max_cat_onehot
        self.cat_smooth = cat_smooth
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.eval_metric = eval_metric
        self.tolerance = tolerance
        self.early_stopping_rule = early_stopping_rule
        self.early_stopping = early_stopping
        self.alpha = alpha
        self.leaf_refit = leaf_refit
        self.tweedie_power = tweedie_power
        self.cat_encoding = cat_encoding
        self.cat_prior_weight = cat_prior_weight
        self.cat_priors = cat_priors
        self.cat_counter = cat_counter
        self.cat_combinations = cat_combinations
        self.random_strength = random_strength
        self.boosting_type = boosting_type
        self.n_permutations = n_permutations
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
        self, X: Any, y: Any, sample_weight: Any = None, eval_set: Any = None
    ) -> BoostRegressor:
        """Fit the model.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), or str
            Targets, or the name of the target column in ``X``. A 2-D ``y``
            fits every column at once with the multi-output squared error
            (CatBoost's ``MultiRMSE``): each tree predicts all targets.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.
        eval_set : tuple, optional
            ``(X_val, y_val)`` or ``(X_val, y_val, sample_weight_val)`` used for
            early stopping and ``evals_result_``.

        Returns
        -------
        self
        """
        self._boost_fit(X, y, sample_weight, eval_set, self._encode_target)
        return self

    def _encode_target(self, y: np.ndarray, fitting: bool) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim > 2:
            raise ValueError(f"y must be 1-D or 2-D, got {y.ndim} dimensions")
        k = 1 if y.ndim == 1 else y.shape[1]
        if fitting:
            self._n_outputs = k
        elif k != self._n_outputs:
            raise ValueError(f"eval_set y has {k} outputs, expected {self._n_outputs}")
        return y

    def _extra_core(self) -> dict[str, Any]:
        return {"n_outputs": self._n_outputs}

    @property
    def n_outputs_(self) -> int:
        """Number of targets (columns of a 2-D ``y``)."""
        self._check_fitted()
        return int(self._summary.get("n_outputs", 1))

    def predict(self, X: Any) -> np.ndarray:
        """Predicted mean (inverse link applied).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predictions (2-D when fitted on a 2-D ``y``).
        """
        pred = self._predict_view(X, "predict")
        return pred if pred.shape[1] > 1 else pred[:, 0]

    def score(self, X: Any, y: Any) -> float:
        """Coefficient of determination R².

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


@document(
    "Gradient boosting classifier; binary and multiclass.",
    overrides={"loss": _LOSS_OVERRIDE_CLF, "n_estimators": _N_ESTIMATORS_AUTO},
    extra="""
    Notes
    -----
    Multiclass problems grow one multi-output tree per iteration (softmax), like
    CatBoost's ``MultiClass`` loss.
    """,
)
class BoostClassifier(_BaseBoost):
    _estimator_type: ClassVar[str | None] = "classifier"
    _requires_y: ClassVar[bool] = True

    def __init__(
        self,
        loss: str = "log_loss",
        *,
        n_estimators: int | str = "auto",
        learning_rate: float = 0.08,
        growth: str = "oblivious",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        max_depth: int | None = 6,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        min_child_weight: float = 0.0,
        l2_reg: float = 3.0,
        l1_reg: float = 0.0,
        min_gain: float = 0.0,
        subsample: float = 0.8,
        sampling: str = "uniform",
        max_features: str | int | float | None = None,
        max_bins: int | Mapping[Any, int] = 254,
        binning: str = "quantile",
        point_masses: bool = True,
        max_cat_onehot: int = 4,
        cat_smooth: float = 10.0,
        early_stopping_rounds: int | None = None,
        validation_fraction: float | None = None,
        eval_metric: str | Sequence[str] | None = None,
        tolerance: float | Sequence[float] = 0.0,
        early_stopping_rule: str = "first",
        early_stopping: Callable[[StopInfo], int | None] | None = None,
        cat_encoding: str = "auto",
        cat_prior_weight: float = 1.0,
        cat_priors: Sequence[float] | None = None,
        cat_counter: bool = False,
        cat_combinations: int | str = "auto",
        random_strength: float = 0.0,
        boosting_type: str = "plain",
        n_permutations: int = 4,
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
        self.loss = loss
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
        self.min_child_weight = min_child_weight
        self.l2_reg = l2_reg
        self.l1_reg = l1_reg
        self.min_gain = min_gain
        self.subsample = subsample
        self.sampling = sampling
        self.max_features = max_features
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.max_cat_onehot = max_cat_onehot
        self.cat_smooth = cat_smooth
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.eval_metric = eval_metric
        self.tolerance = tolerance
        self.early_stopping_rule = early_stopping_rule
        self.early_stopping = early_stopping
        self.cat_encoding = cat_encoding
        self.cat_prior_weight = cat_prior_weight
        self.cat_priors = cat_priors
        self.cat_counter = cat_counter
        self.cat_combinations = cat_combinations
        self.random_strength = random_strength
        self.boosting_type = boosting_type
        self.n_permutations = n_permutations
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _encode_y(self, y: np.ndarray, *, fitting: bool) -> np.ndarray:
        if fitting:
            check_classification_target(y)
            self.classes_, codes = np.unique(y, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError(
                    "classification needs samples of at least 2 classes in the data, but "
                    "the data contains only one class"
                )
            return codes.astype(np.float64)
        idx = np.searchsorted(self.classes_, y)
        idx = np.clip(idx, 0, len(self.classes_) - 1)
        if not np.all(self.classes_[idx] == y):
            raise ValueError("eval_set contains labels not seen in training")
        return idx.astype(np.float64)

    def _extra_core(self) -> dict[str, Any]:
        return {"n_classes": len(self.classes_)}

    def fit(
        self, X: Any, y: Any, sample_weight: Any = None, eval_set: Any = None
    ) -> BoostClassifier:
        """Fit the model.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or str
            Class labels, or the name of the label column in ``X``.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.
        eval_set : tuple, optional
            ``(X_val, y_val)`` or ``(X_val, y_val, sample_weight_val)`` used for
            early stopping and ``evals_result_``.

        Returns
        -------
        self
        """
        self._boost_fit(X, y, sample_weight, eval_set, self._encode_y)
        return self

    @property
    def n_classes_(self) -> int:
        """Number of classes."""
        return len(self.classes_)

    def decision_function(self, X: Any) -> np.ndarray:
        """Raw scores (log-odds / softmax logits).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,) for binary, (n_samples, n_classes) otherwise
            Raw scores.
        """
        raw = self._predict_view(X, "raw")
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities, columns ordered as ``classes_``.
        """
        p = self._predict_view(X, "predict")
        if p.shape[1] == 1:
            return np.column_stack([1.0 - p[:, 0], p[:, 0]])
        return p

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
        """Accuracy.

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


def check_group_ids(g: np.ndarray) -> None:
    """Raise if a query group id is missing (NaN, None, ``pd.NA``, ``NaT``).

    A missing id names no group: rows without one would otherwise be ranked
    against each other as one made-up group.
    """
    if g.dtype.kind in "fc":
        missing = bool(np.isnan(g).any())
    elif g.dtype.kind in "mM":
        missing = bool(np.isnat(g).any())
    elif g.dtype.kind == "O":
        missing = any(
            v is None
            or (isinstance(v, float) and v != v)
            or type(v).__name__ in ("NAType", "NaTType")
            for v in g.tolist()
        )
    else:
        missing = False
    if missing:
        raise ValueError("group ids have missing values: every row needs a query group")


def group_ids(group: Any, n: int) -> np.ndarray:
    """Query group of every row as ``uint64`` ids (integers kept, others coded)."""
    g = np.asarray(group)
    if g.ndim != 1 or g.shape[0] != n:
        raise ValueError(f"group must have one value per row ({n}), got shape {g.shape}")
    check_group_ids(g)
    if g.dtype.kind == "u":
        return np.ascontiguousarray(g, dtype=np.uint64)
    if g.dtype.kind == "i":
        return np.ascontiguousarray(g, dtype=np.int64).view(np.uint64)
    if g.dtype.kind == "f" and np.all(np.isfinite(g)) and np.all(g == np.round(g)):
        return np.ascontiguousarray(g, dtype=np.int64).view(np.uint64)
    try:
        _, codes = np.unique(g, return_inverse=True)
    except TypeError as e:
        raise ValueError("group ids must be numbers or strings, without missing values") from e
    return np.ascontiguousarray(codes.ravel(), dtype=np.uint64)


def ranking_score(
    y_true: Any,
    y_score: Any,
    group: Any,
    metric: str = "ndcg@10",
    sample_weight: Any = None,
) -> float:
    """Ranking metric averaged over query groups.

    Rows are ranked by ``y_score`` (descending) within their group; ties count
    against the more relevant row.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Relevance labels (relevant: label > 0 for MAP, MRR, precision, recall).
    y_score : array-like of shape (n_samples,)
        Predicted scores.
    group : array-like of shape (n_samples,)
        Query group of every row, in any order.
    metric : str, default="ndcg@10"
        ``'ndcg'``, ``'ndcg_linear'``, ``'map'``, ``'mrr'``, ``'err'`` (optionally
        cut at ``@k``), ``'precision@k'``, ``'recall@k'`` or ``'query_auc'``.
    sample_weight : array-like of shape (n_samples,), optional
        Group weights, repeated on every row of the group.

    Returns
    -------
    float
        The weighted mean of the metric over the groups.

    Examples
    --------
    Query 1 puts a relevant row first, query 2 second: MRR = (1 + 1/2) / 2.

    >>> relevance = [2, 0, 1, 1, 0]
    >>> scores = [0.9, 0.1, 0.5, 0.2, 0.3]
    >>> bamboo_forest.ranking_score(relevance, scores, [1, 1, 1, 2, 2], "mrr")
    0.75
    """
    y = np.ascontiguousarray(y_true, dtype=np.float64)
    pred = np.ascontiguousarray(y_score, dtype=np.float64)
    w = None if sample_weight is None else check_sample_weight(sample_weight, len(y))
    return _core.ranking_metric(metric, y, pred, group_ids(group, len(y)), w)


@document(
    "Gradient boosting for learning to rank.",
    overrides={
        "n_estimators": (
            "int or 'auto'",
            "Number of boosting iterations (trees). ``'auto'`` chooses it from the data "
            "as :class:`BoostRegressor` does, holding out 10% of the query groups whole "
            "when there is no validation data (not yet the default: it was not "
            "measured on ranking datasets).",
        ),
        "loss": (
            "{'yetirank', 'lambdarank', 'pairwise', 'xendcg', 'query_rmse', 'query_softmax'}",
            "Ranking loss: ``'yetirank'`` (pairwise logistic loss on neighbours of "
            "randomly perturbed rankings, CatBoost's default), ``'lambdarank'`` "
            "(LambdaMART: pairs weighted by the change of NDCG or MAP), ``'pairwise'`` "
            "(RankNet: every pair of rows with different labels), ``'xendcg'`` "
            "(cross-entropy of softmax scores and randomised gains), ``'query_rmse'`` "
            "(squared error up to a shift per group) or ``'query_softmax'`` "
            "(cross-entropy of the softmax of the scores within each group).",
        ),
        "eval_metric": (
            "str, list of str or None",
            "Validation metrics (the first one chooses the best iteration): "
            "``'ndcg'``, ``'ndcg_linear'``, ``'map'``, ``'mrr'``, "
            "``'err'`` (optionally cut at ``@k``, e.g. ``'ndcg@10'``), ``'precision@k'``, "
            "``'recall@k'`` or ``'query_auc'``; ``None`` = NDCG (MAP for "
            "``rank_metric='map'``).",
        ),
        "validation_fraction": (
            "float or None",
            "If set and no ``eval_set`` is given, hold out this fraction of the query "
            "groups for early stopping.",
        ),
    },
    extra="""
    Notes
    -----
    Rows are scored one by one; the losses only compare rows of the same query
    group, so ``predict`` returns scores whose order within a group matters, not
    their scale. Sample weights are per group (every row of a group carries
    the group's weight). See :doc:`/algorithms/ranking`.
    """,
)
class BoostRanker(_BaseBoost):
    _kind: ClassVar[str] = "rank"
    _estimator_type: ClassVar[str | None] = None
    _requires_y: ClassVar[bool] = True
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {
        "validation_fraction",
        "early_stopping",
    }

    def __init__(
        self,
        loss: str = "yetirank",
        *,
        n_estimators: int | str = 500,
        learning_rate: float = 0.08,
        growth: str = "oblivious",
        oblique: bool = False,
        oblique_space: str = "bin",
        oblique_features: float | None = None,
        oblique_projections: int | None = None,
        max_depth: int | None = 6,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        min_child_weight: float = 0.0,
        l2_reg: float = 3.0,
        l1_reg: float = 0.0,
        min_gain: float = 0.0,
        subsample: float = 0.8,
        sampling: str = "uniform",
        max_features: str | int | float | None = None,
        max_bins: int | Mapping[Any, int] = 254,
        binning: str = "quantile",
        point_masses: bool = True,
        max_cat_onehot: int = 4,
        cat_smooth: float = 10.0,
        early_stopping_rounds: int | None = None,
        validation_fraction: float | None = None,
        eval_metric: str | Sequence[str] | None = None,
        tolerance: float | Sequence[float] = 0.0,
        early_stopping_rule: str = "first",
        early_stopping: Callable[[StopInfo], int | None] | None = None,
        rank_metric: str | None = None,
        rank_top_k: int | None = None,
        rank_pairs_per_sample: int | None = None,
        rank_sigma: float = 1.0,
        rank_exp_gain: bool = True,
        rank_normalize: bool = True,
        rank_score_normalize: bool = True,
        rank_permutations: int = 10,
        rank_decay: float = 0.85,
        rank_neighbors: int = 1,
        cat_encoding: str = "auto",
        cat_prior_weight: float = 1.0,
        cat_priors: Sequence[float] | None = None,
        cat_counter: bool = False,
        cat_combinations: int | str = 1,
        random_strength: float = 0.0,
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
        self.loss = loss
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
        self.min_child_weight = min_child_weight
        self.l2_reg = l2_reg
        self.l1_reg = l1_reg
        self.min_gain = min_gain
        self.subsample = subsample
        self.sampling = sampling
        self.max_features = max_features
        self.max_bins = max_bins
        self.binning = binning
        self.point_masses = point_masses
        self.max_cat_onehot = max_cat_onehot
        self.cat_smooth = cat_smooth
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.eval_metric = eval_metric
        self.tolerance = tolerance
        self.early_stopping_rule = early_stopping_rule
        self.early_stopping = early_stopping
        self.rank_metric = rank_metric
        self.rank_top_k = rank_top_k
        self.rank_pairs_per_sample = rank_pairs_per_sample
        self.rank_sigma = rank_sigma
        self.rank_exp_gain = rank_exp_gain
        self.rank_normalize = rank_normalize
        self.rank_score_normalize = rank_score_normalize
        self.rank_permutations = rank_permutations
        self.rank_decay = rank_decay
        self.rank_neighbors = rank_neighbors
        self.cat_encoding = cat_encoding
        self.cat_prior_weight = cat_prior_weight
        self.cat_priors = cat_priors
        self.cat_counter = cat_counter
        self.cat_combinations = cat_combinations
        self.random_strength = random_strength
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _core_extra(self, n: int, total_weight: float) -> dict[str, Any]:
        return {}

    def fit(
        self, X: Any, y: Any, group: Any, sample_weight: Any = None, eval_set: Any = None
    ) -> BoostRanker:
        """Fit the model.

        Parameters
        ----------
        X : array-like, pandas/polars DataFrame or mapping
            Training data.
        y : array-like of shape (n_samples,) or str
            Relevance labels (larger is more relevant), or the name of their
            column in ``X``.
        group : array-like of shape (n_samples,) or str
            Query group of every row (any ids, rows of a group in any order), or
            the name of its column in ``X``. Missing ids (NaN, ``None``) are an
            error.
        sample_weight : array-like of shape (n_samples,), optional
            Group weights: every row of a group must carry the same weight.
        eval_set : tuple, optional
            ``(X_val, y_val, group_val)`` or ``(X_val, y_val, group_val,
            sample_weight_val)`` used for early stopping and ``evals_result_``.

        Returns
        -------
        self
        """
        exclude: tuple[str, ...] = ()
        if isinstance(group, str):
            exclude = (group,)
            group = column_as_array(X, group)
        columns, y = self._prepare_fit(X, y, exclude)
        n = len(y)
        y = np.asarray(y, dtype=np.float64)
        g = group_ids(group, n)
        sample_weight = check_sample_weight(sample_weight, n)
        eval_data: tuple[list[CoreColumn], np.ndarray, np.ndarray | None] | None = None
        eval_group: np.ndarray | None = None
        if eval_set is None and self.validation_fraction is not None:
            tr, val = self._split_groups(g, self.validation_fraction, _seed(self.random_state))
            columns = to_core_columns(take_rows(X, tr), self._schema)
            eval_data = (
                to_core_columns(take_rows(X, val), self._schema),
                y[val],
                None if sample_weight is None else sample_weight[val],
            )
            eval_group = g[val]
            y, g = y[tr], g[tr]
            if sample_weight is not None:
                sample_weight = sample_weight[tr]
        elif eval_set is not None:
            if not isinstance(eval_set, (tuple, list)) or len(eval_set) not in (3, 4):
                raise ValueError(
                    "eval_set must be (X_val, y_val, group_val) or "
                    "(X_val, y_val, group_val, sample_weight_val)"
                )
            Xv, yv = eval_set[0], np.asarray(eval_set[1], dtype=np.float64)
            wv = None if len(eval_set) == 3 else check_sample_weight(eval_set[3], len(yv))
            eval_data = (to_core_columns(Xv, self._schema), yv, wv)
            eval_group = group_ids(eval_set[2], len(yv))
        if (
            self.early_stopping_rounds is not None
            and eval_data is None
            and self.n_estimators != "auto"
        ):
            raise ValueError(
                "early_stopping_rounds needs eval_set, validation_fraction or n_estimators='auto'"
            )
        self._fit_core(
            columns,
            y,
            sample_weight,
            {},
            eval_data,
            group=g,
            eval_group=eval_group,
        )
        return self

    @staticmethod
    def _split_groups(g: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows of the training and validation groups (a fraction of the groups)."""
        if not 0.0 < fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")
        ids = np.unique(g)
        if len(ids) < 2:
            raise ValueError("validation_fraction needs at least 2 query groups")
        perm = np.random.default_rng(seed).permutation(len(ids))
        n_val = min(len(ids) - 1, max(1, round(len(ids) * fraction)))
        held = np.isin(g, ids[perm[:n_val]])
        return np.flatnonzero(~held), np.flatnonzero(held)

    def predict(self, X: Any) -> np.ndarray:
        """Ranking scores: within a query group, rows are ranked by decreasing score.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Scores.
        """
        return self._predict_view(X, "raw")[:, 0]

    def score(self, X: Any, y: Any, group: Any) -> float:
        """NDCG@10 averaged over the query groups.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        y : array-like
            Relevance labels.
        group : array-like
            Query group of every row.

        Returns
        -------
        float
            NDCG@10 (see :func:`bamboo_forest.ranking_score`).
        """
        return ranking_score(y, self.predict(X), group, "ndcg@10")
