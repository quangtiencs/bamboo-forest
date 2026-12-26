"""Feature importance: mean decrease in impurity, permutation importance and SHAP.

Three ways to ask which features a fitted model relies on:

* :func:`mdi` reads the split gains stored in the trees (mean decrease in
  impurity). It costs nothing, but it is measured on the training data and
  favours features with many distinct values.
* :func:`permutation` measures how much a score drops when the values of an
  input column are shuffled, on data of your choice (held-out data for an
  honest estimate). It works on input columns, so a text column or the
  coordinates behind geographic features count as one.
* :func:`shap` gives every feature its exact contribution to every
  prediction (TreeSHAP); :meth:`ShapExplanation.importance` averages their
  magnitudes.

Each returns an object with the scores and what they were computed from,
which :mod:`bamboo_forest.plotting` draws. The computations run in the native
core; this module only adapts inputs and outputs.

>>> import numpy as np
>>> from bamboo_forest import RandomForestRegressor, importance
>>> rng = np.random.default_rng(0)
>>> X = rng.random((300, 3))
>>> y = 4 * X[:, 0] + X[:, 1]
>>> model = RandomForestRegressor(n_estimators=20).fit(X, y)
>>> importance.permutation(model, X, y).order().tolist()
[0, 1, 2]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._boost import group_ids
from bamboo_forest._data import n_rows

__all__ = ["Importance", "ShapExplanation", "mdi", "permutation", "shap"]


@dataclass(frozen=True, repr=False)
class Importance:
    """Importance scores of a model's features, with how they were computed.

    Attributes
    ----------
    method : {"mdi", "permutation", "shap", "partial_dependence"}
        How the scores were computed (``"partial_dependence"``: by
        :meth:`bamboo_forest.inspection.PartialDependence.importance`).
    feature_names : ndarray of str
        One name per scored feature: the model's features for ``"mdi"`` and
        ``"shap"``, the input columns (or groups of them) for
        ``"permutation"``.
    importances_mean : ndarray of shape (n_features,)
        The importance of every feature.
    importances_std : ndarray of shape (n_features,)
        Standard deviation of the draws behind each mean (over trees, repeats
        or rows).
    importances : ndarray of shape (n_features, n_draws)
        The draws: per-tree shares (``"mdi"``), score drops of every repeat
        (``"permutation"``), absolute SHAP values of every row (``"shap"``).
    metadata : dict
        Method-specific details: ``label`` (what the values measure, used as
        the axis label of plots), ``title`` and ``subtitle`` (what the values
        were computed on), and for permutation importance
        ``scoring``, ``baseline_score``, ``higher_is_better``, ``n_repeats``,
        ``random_state`` and ``n_samples``.
    """

    method: str
    feature_names: np.ndarray
    importances_mean: np.ndarray
    importances_std: np.ndarray
    importances: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def order(self) -> np.ndarray:
        """Feature indices from the most to the least important.

        Returns
        -------
        ndarray of int
            Indices into ``feature_names``; ties keep the feature order.
        """
        return np.argsort(-self.importances_mean, kind="stable")

    def to_frame(self) -> Any:
        """Return the scores as a pandas DataFrame, most important first (needs pandas).

        Returns
        -------
        pandas.DataFrame
            Columns ``feature``, ``importance`` and ``std``.
        """
        import pandas as pd  # optional dependency

        o = self.order()
        return pd.DataFrame(
            {
                "feature": self.feature_names[o],
                "importance": self.importances_mean[o],
                "std": self.importances_std[o],
            }
        ).reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.feature_names)

    def __repr__(self) -> str:
        o = self.order()
        rows = [f"Importance(method={self.method!r}, {self.metadata.get('label', '')})"]
        width = max((len(str(n)) for n in self.feature_names[o[:10]]), default=0)
        rows.extend(
            f"  {self.feature_names[i]!s:<{width}}  "
            f"{self.importances_mean[i]: .4f} ± {self.importances_std[i]:.4f}"
            for i in o[:10]
        )
        if len(o) > 10:
            rows.append(f"  ... {len(o) - 10} more")
        return "\n".join(rows)


@dataclass(frozen=True, repr=False)
class ShapExplanation:
    """Exact SHAP values of a set of rows, with the feature values they explain.

    Attributes
    ----------
    values : ndarray of shape (n_samples, n_features) or (n_samples, n_features, n_outputs)
        Contribution of every feature to every row's raw output (see
        ``output_label``); the last axis is present when the raw output has
        several values (classes, distribution parameters).
    base_values : ndarray of shape (n_samples,) or (n_samples, n_outputs)
        The expected raw output: ``base_values + values.sum(axis=1)`` is the
        raw output of every row.
    data : ndarray of shape (n_samples, n_features)
        The value of every model feature (category codes for categorical
        features, NaN when missing), as the model sees it: derived features
        (text tokens, geographic layers) included.
    feature_names : ndarray of str
        The model's features (``feature_names_`` of the model).
    output_names : ndarray or None
        Name of every output (classes, distribution parameters); ``None`` for
        a single output.
    interactions : ndarray or None
        SHAP interaction values of shape ``(n_samples, n_features, n_features[,
        n_outputs])``, when requested.
    metadata : dict
        ``output_label`` (the unit of the values), ``algorithm``
        (``"path_dependent"`` or ``"interventional"``), ``n_background`` and
        ``categories`` (the labels of string categories, by feature).
    """

    values: np.ndarray
    base_values: np.ndarray
    data: np.ndarray
    feature_names: np.ndarray
    output_names: np.ndarray | None = None
    interactions: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_outputs(self) -> int:
        """Number of raw outputs explained."""
        return 1 if self.values.ndim == 2 else self.values.shape[2]

    def output_index(self, output: Any = None) -> int | None:
        """Position of ``output`` (a name of ``output_names`` or an index).

        Parameters
        ----------
        output : str, int or None
            An output name or position; ``None`` for a single-output model.

        Returns
        -------
        int or None
            ``None`` for a single-output model.
        """
        if self.n_outputs == 1:
            if output not in (None, 0):
                raise ValueError("this explanation has a single output")
            return None
        if output is None:
            raise ValueError(
                f"the model has {self.n_outputs} outputs: choose one with output= "
                f"(one of {list(self.output_names) if self.output_names is not None else []})"
            )
        names = [] if self.output_names is None else list(self.output_names)
        if output in names:
            return names.index(output)
        if isinstance(output, (int, np.integer)) and 0 <= int(output) < self.n_outputs:
            return int(output)
        raise ValueError(f"unknown output {output!r}; outputs are {names}")

    def select(self, output: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """SHAP values and base values of one output.

        Parameters
        ----------
        output : str, int or None
            Output name or position (required when there are several outputs).

        Returns
        -------
        values : ndarray of shape (n_samples, n_features)
        base_values : ndarray of shape (n_samples,)
        """
        k = self.output_index(output)
        if k is None:
            return self.values, self.base_values
        return self.values[:, :, k], self.base_values[:, k]

    def importance(self, output: Any = None) -> Importance:
        """Mean absolute SHAP value of every feature.

        Parameters
        ----------
        output : str, int or None
            Output to score; with several outputs and ``None``, the absolute
            values are summed over the outputs.

        Returns
        -------
        Importance
            ``method="shap"``; the draws are the absolute values of every row.
        """
        if output is None and self.n_outputs > 1:
            draws = np.abs(self.values).sum(axis=2)
            which = "summed over outputs"
        else:
            draws = np.abs(self.select(output)[0])
            k = self.output_index(output)
            which = None if k is None else f"output {self._output_name(k)}"
        unit = self.metadata.get("output_label", "raw output")
        label = f"mean |SHAP value| ({unit}{', ' + which if which else ''})"
        return Importance(
            method="shap",
            feature_names=self.feature_names,
            importances_mean=draws.mean(axis=0),
            importances_std=draws.std(axis=0),
            importances=draws.T,
            metadata={
                "label": label,
                "title": "SHAP feature importance",
                "subtitle": f"{len(draws)} rows, {self.metadata.get('algorithm', '')}".replace(
                    "_", "-"
                ),
                "n_samples": len(draws),
                "output": which,
            },
        )

    def _output_name(self, k: int) -> str:
        return str(self.output_names[k]) if self.output_names is not None else str(k)

    def __repr__(self) -> str:
        return (
            f"ShapExplanation({self.values.shape[0]} rows, {len(self.feature_names)} "
            f"features, {self.n_outputs} output(s), {self.metadata.get('algorithm')})"
        )


def _check_model(model: Any) -> BambooForestEstimator:
    if not isinstance(model, BambooForestEstimator):
        raise TypeError(f"expected a Bamboo Forest estimator, got {type(model).__name__}")
    model._check_fitted()
    return model


def _n_jobs(model: Any) -> int:
    return int(getattr(model, "n_jobs", -1) or -1)


def mdi(model: Any) -> Importance:
    """Mean decrease in impurity: the split gains of every tree.

    Every tree's gains are normalised to sum to one; the importance of a
    feature is their mean over the trees, normalised again (the model's
    ``feature_importances_``), and its standard deviation is taken over the
    trees. Gains are measured on the training data: they credit features the
    trees split on, even when the splits fit noise, and favour features with
    many candidate thresholds. Use :func:`permutation` on held-out data to
    check them.

    Parameters
    ----------
    model : fitted forest, booster, ranker, probabilistic regressor, causal or survival forest
        The model to inspect.

    Returns
    -------
    Importance
        ``method="mdi"``, one score per model feature (``feature_names_``);
        the draws are the per-tree shares.
    """
    est: Any = _check_model(model)
    per_tree = np.asarray(est._model.tree_importances())
    names = np.asarray(est.feature_names_, dtype=object)
    mean = per_tree.mean(axis=0) if len(per_tree) else np.zeros(len(names))
    total = mean.sum()
    scale = 1.0 / total if total > 0 else 0.0
    draws = (per_tree * scale).T
    return Importance(
        method="mdi",
        feature_names=names,
        importances_mean=mean * scale,
        importances_std=draws.std(axis=1) if draws.size else np.zeros(len(names)),
        importances=draws,
        metadata={
            "label": "mean decrease in impurity (share of the total split gain)",
            "title": "Mean decrease in impurity",
            "subtitle": f"split gains of {len(per_tree)} trees, on the training data",
            "n_trees": len(per_tree),
        },
    )


def _target(model: Any, y: Any, n: int) -> np.ndarray:
    """Targets as the core scores them: class codes, or row-major outputs."""
    y = np.asarray(y)
    classes = getattr(model, "classes_", None)
    if classes is not None:
        if y.shape != (n,):
            raise ValueError(f"y must have one label per row ({n}), got shape {y.shape}")
        idx = np.clip(np.searchsorted(classes, y), 0, len(classes) - 1)
        if not np.all(classes[idx] == y):
            unknown = sorted(set(y[classes[idx] != y].tolist()), key=str)[:5]
            raise ValueError(f"y has labels unseen during fit: {unknown}")
        return idx.astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim not in (1, 2) or y.shape[0] != n:
        raise ValueError(f"y must have one row per sample ({n}), got shape {y.shape}")
    return np.ascontiguousarray(y.reshape(-1))


def _column_sources(model: Any) -> list[str]:
    """Input column of every core column, in the order the core receives them."""
    schema = model._schema
    return [f.source for f in schema.features if not f.derived] + list(schema.texts)


def _groups(model: Any, columns: Any) -> tuple[list[str], list[list[int]]]:
    sources = _column_sources(model)
    by_source: dict[str, list[int]] = {}
    for p, s in enumerate(sources):
        by_source.setdefault(s, []).append(p)

    def positions(name: Any) -> list[int]:
        if name not in by_source:
            raise ValueError(f"unknown input column {name!r}; columns are {list(by_source)}")
        return by_source[name]

    if columns is None:
        names = [s for s in model._schema.sources if s in by_source]
        return names, [by_source[s] for s in names]
    if isinstance(columns, Mapping):
        labels, groups = [], []
        for label, members in columns.items():
            members = [members] if isinstance(members, str) else list(members)
            if not members:
                raise ValueError(f"group {label!r} has no column")
            labels.append(str(label))
            groups.append(sorted({p for m in members for p in positions(m)}))
        return labels, groups
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a list of input column names or a dict of groups")
    return [str(c) for c in columns], [positions(c) for c in columns]


def permutation(
    model: Any,
    X: Any,
    y: Any,
    *,
    columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    scoring: str | None = None,
    n_repeats: int = 5,
    sample_weight: Any = None,
    group: Any = None,
    random_state: int = 0,
) -> Importance:
    """Permutation importance: the drop of a score when a column is shuffled.

    Each input column (or group of columns) is shuffled across the rows of
    ``X``, ``n_repeats`` times, and the model rescored; the importance is the
    mean drop from the score on the unshuffled data, signed so that a positive
    value means the model got worse. Shuffling breaks the column's link with
    the target and keeps its distribution. On held-out data it measures what
    the model relies on to generalise; correlated columns share their
    importance (shuffling one leaves the information in the other), so group
    them with ``columns``.

    Parameters
    ----------
    model : fitted random forest, booster, ranker or probabilistic regressor
        The model to inspect.
    X : array-like or DataFrame
        Rows to score on, in the format of the training data.
    y : array-like
        Their targets (labels for classifiers).
    columns : list of str or dict of str to list of str, optional
        The input columns to permute, one by one (default: every input
        column; ``f0``, ``f1``, ... for arrays), or named groups of columns
        permuted together by the same row order (``{"position": ["lat",
        "lng"]}``). A vector column or a text column always moves as a whole.
    scoring : str, optional
        Score to compare: a metric name (``"accuracy"``, ``"log_loss"``,
        ``"auc"``; ``"r2"``, ``"rmse"``, ``"mae"``, ``"poisson_deviance"``,
        ``"pinball:0.9"``...; ranking metrics such as ``"ndcg@10"``), or ``"log_likelihood"`` /
        ``"crps"`` for probabilistic regression. Defaults to the estimator's
        ``score``: accuracy, R², NDCG@10 or the mean log-likelihood.
    n_repeats : int, default=5
        Number of permutations of every column.
    sample_weight : array-like of shape (n_samples,), optional
        Weights of the rows in the score.
    group : array-like of shape (n_samples,), optional
        Query group of every row (rankers).
    random_state : int, default=0
        Seed of the permutations (results do not depend on ``n_jobs``).

    Returns
    -------
    Importance
        ``method="permutation"``, one score per column or group; the draws are
        the score drops of the repeats, and ``metadata`` holds ``scoring``,
        ``baseline_score`` and ``higher_is_better``.
    """
    est: Any = _check_model(model)
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    if random_state < 0:
        raise ValueError("random_state must be a non-negative integer")
    n = n_rows(X)
    names, groups = _groups(est, columns)
    target = _target(est, y, n)
    w = None if sample_weight is None else np.ascontiguousarray(sample_weight, dtype=np.float64)
    g = None if group is None else group_ids(group, n)
    scoring_name = scoring or est._model.default_scoring()
    baseline, scores, higher = est._model.permutation_importance(
        est._columns(X),
        target,
        scoring_name,
        groups,
        int(n_repeats),
        int(random_state),
        _n_jobs(est),
        w,
        g,
    )
    draws = (baseline - scores) if higher else (scores - baseline)
    change = "decrease" if higher else "increase"
    return Importance(
        method="permutation",
        feature_names=np.asarray(names, dtype=object),
        importances_mean=draws.mean(axis=1),
        importances_std=draws.std(axis=1),
        importances=draws,
        metadata={
            "label": f"{change} in {scoring_name} after permutation",
            "title": "Permutation importance",
            "subtitle": (
                f"{scoring_name} = {baseline:.4g} before permutation, "
                f"{n_repeats} repeats on {n} rows"
            ),
            "scoring": scoring_name,
            "baseline_score": float(baseline),
            "higher_is_better": bool(higher),
            "n_repeats": int(n_repeats),
            "random_state": int(random_state),
            "n_samples": n,
        },
    )


def _output_label(est: Any) -> str:
    kind = est._model.kind
    name = type(est).__name__
    if kind == "forest":
        return "probability" if hasattr(est, "classes_") else "prediction"
    if kind == "probreg":
        return "raw distribution parameter"
    if kind == "rank":
        return "ranking score"
    if hasattr(est, "classes_"):
        return "log-odds" if len(est.classes_) == 2 else "raw class score (logit)"
    if getattr(est, "loss", None) in ("poisson", "gamma", "tweedie"):
        return "raw score (log of the mean)"
    return "raw score" if name != "BoostRegressor" else "prediction"


def _output_names(est: Any, k: int) -> np.ndarray | None:
    if k == 1:
        return None
    classes = getattr(est, "classes_", None)
    if classes is not None and len(classes) == k:
        return np.asarray(classes)
    params = est._summary.get("param_names")
    if params is not None and len(params) == k:
        return np.asarray(params, dtype=object)
    return np.asarray([f"output {j}" for j in range(k)], dtype=object)


def shap(
    model: Any,
    X: Any,
    *,
    background: Any = None,
    interactions: bool = False,
) -> ShapExplanation:
    """Exact SHAP values (TreeSHAP) of the rows of ``X``.

    See :meth:`~bamboo_forest.RandomForestRegressor.shap_values` for the
    algorithms: path-dependent without ``background``, interventional with
    it.

    Parameters
    ----------
    model : fitted random forest, booster, ranker or probabilistic regressor
        The model to explain.
    X : array-like or DataFrame
        Rows to explain.
    background : array-like or DataFrame, optional
        Reference rows for interventional SHAP values.
    interactions : bool, default=False
        Also compute SHAP interaction values (path-dependent only; about
        ``2 x (features per tree)`` times the cost).

    Returns
    -------
    ShapExplanation
        Values, base values and the feature values they explain.
    """
    est: Any = _check_model(model)
    if not hasattr(est, "shap_values"):
        raise TypeError(f"{type(est).__name__} has no SHAP values")
    if interactions and background is not None:
        raise ValueError("interaction values are path-dependent: pass no background")
    raw = est.shap_values(X, background=background)
    values, base = raw[:, :-1], raw[:, -1]
    k = 1 if raw.ndim == 2 else raw.shape[2]
    inter = None
    if interactions:
        inter = est.shap_interaction_values(X)[:, :-1, :-1]
    categories = {
        f.name: list(f.categories)
        for f in est._schema.features
        if f.kind == "categorical" and f.categories is not None
    }
    return ShapExplanation(
        values=values,
        base_values=base,
        data=est._predict_view(X, "features"),
        feature_names=np.asarray(est.feature_names_, dtype=object),
        output_names=_output_names(est, k),
        interactions=inter,
        metadata={
            "output_label": _output_label(est),
            "algorithm": "path_dependent" if background is None else "interventional",
            "n_background": 0 if background is None else n_rows(background),
            "categories": categories,
        },
    )
