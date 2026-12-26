"""Feature effects: partial dependence, ICE, accumulated local effects.

:func:`partial_dependence` asks *how* a fitted model's prediction changes with
one input column, on a sample of rows:

* **individual conditional expectation** (ICE): the prediction of every row
  as the column runs over a grid of values, the other columns fixed;
* **partial dependence**: the mean of those curves. Setting one column while
  keeping the others builds rows that may not exist when columns are
  correlated (a house of 20 rooms with 1 bedroom), where the model
  extrapolates;
* **accumulated local effects** (ALE): prediction changes measured only on
  rows near each grid value, then accumulated; they stay where the data are.
  Partial dependence and ALE disagree where the model extrapolates;
* **conditional means**: rows grouped by their own value of the column, with
  their mean prediction and, given ``y``, their mean target (what the data
  show, effects of correlated columns included);
* the prediction of every row with the column **missing**.

ICE curves are summarized as they are computed (partial dependence,
quantiles, spread) and only a sample of them is kept (``n_ice``), so memory
does not grow with the number of rows.

The result holds everything :func:`bamboo_forest.plotting.plot_partial_dependence`
draws. The computations run in the native core; this module only adapts
inputs and outputs.

>>> import numpy as np
>>> from bamboo_forest import BoostRegressor, inspection
>>> rng = np.random.default_rng(0)
>>> X = rng.random((500, 2))
>>> model = BoostRegressor().fit(X, 3 * X[:, 0] + X[:, 1] ** 2)
>>> pd = inspection.partial_dependence(model, X)
>>> e = pd["f0"]
>>> round(float(e.average[-1, 0] - e.average[0, 0]), 1)
2.8
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bamboo_forest._data import n_rows
from bamboo_forest.importance import (
    Importance,
    _check_model,
    _n_jobs,
    _output_label,
    _output_names,
    _target,
)

__all__ = ["FeatureEffect", "PartialDependence", "partial_dependence"]

#: Default response (core view) of the models without a ``predict`` view.
_DEFAULT_RESPONSE = {"isolation": "score_samples", "density": "log_density"}


@dataclass(frozen=True, repr=False)
class FeatureEffect:
    """Effects of one feature, computed on the sampled rows.

    ``n`` is the number of sampled rows, ``m`` that of the ICE curves kept,
    ``G`` the number of grid values, ``k`` the number of outputs of the
    response (one per class for classifiers with probabilities) and ``Q``
    that of ``quantile_levels``.

    Attributes
    ----------
    feature : str
        Feature name (an input column, ``emb[0]`` for a vector dimension).
    kind : {"numerical", "categorical"}
        Kind of the feature.
    grid : ndarray of shape (G,)
        The values the feature is set to: quantiles of the column (all its
        values when it has few), or its most frequent category codes.
    categories : list or None
        Category labels of ``grid`` (categorical features).
    average : ndarray of shape (G, k)
        Partial dependence: the mean of the ICE curves of all ``n`` rows.
    quantile_levels : ndarray of shape (Q,)
        Levels of ``quantiles``: 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95.
    quantiles : ndarray of shape (Q, G, k)
        Quantiles of the ICE curves of all rows at every grid value.
    centered_quantiles : ndarray of shape (Q, G, k)
        The same for curves shifted to start at zero (each minus its value
        at the first grid value).
    spread : ndarray of shape (k,)
        :meth:`heterogeneity` of each output.
    ice : ndarray of shape (m, G, k)
        ICE curves of a sample of the rows (``PartialDependence.ice_rows``):
        the prediction of each with the feature set to every grid value.
    ale : ndarray of shape (G, k) or None
        Accumulated local effects at the grid values, on the scale of the
        predictions: centred so their mean over the rows is the mean
        prediction (numerical features only).
    missing : ndarray of shape (m, k)
        Prediction of the same sample of rows with the feature missing.
    missing_average : ndarray of shape (k,)
        Mean prediction of all rows with the feature missing.
    missing_quantiles, centered_missing_quantiles : ndarray of shape (Q, k)
        Their quantiles, plain and minus each curve's first value.
    values : ndarray of shape (n,)
        The feature's value in every row (category codes; NaN when missing).
    counts : ndarray of shape (G,)
        Rows whose value is nearest each grid value.
    mean_prediction : ndarray of shape (G, k)
        Their mean prediction (NaN for an empty group).
    mean_target : ndarray of shape (G, k) or None
        Their mean target (class frequencies for classifiers), when ``y``
        was given.
    missing_count : int
        Rows with the feature missing.
    missing_prediction, missing_target : ndarray of shape (k,)
        Their mean prediction and mean target (NaN without such rows; the
        target ``None`` without ``y``).
    """

    feature: str
    kind: str
    grid: np.ndarray
    categories: list[Any] | None
    average: np.ndarray
    quantile_levels: np.ndarray
    quantiles: np.ndarray
    centered_quantiles: np.ndarray
    spread: np.ndarray
    ice: np.ndarray
    ale: np.ndarray | None
    missing: np.ndarray
    missing_average: np.ndarray
    missing_quantiles: np.ndarray
    centered_missing_quantiles: np.ndarray
    values: np.ndarray
    counts: np.ndarray
    mean_prediction: np.ndarray
    mean_target: np.ndarray | None
    missing_count: int
    missing_prediction: np.ndarray
    missing_target: np.ndarray | None

    def grid_labels(self) -> list[str]:
        """Labels of the grid values: category names, or the numbers."""
        if self.kind == "categorical":
            cats = self.categories
            return [
                str(cats[int(g)]) if cats is not None and int(g) < len(cats) else str(int(g))
                for g in self.grid
            ]
        return [f"{g:.4g}" for g in self.grid]

    def _levels(self, coverage: float) -> tuple[int, int]:
        levels = np.round(self.quantile_levels, 6).tolist()
        lo, hi = round((1 - coverage) / 2, 6), round((1 + coverage) / 2, 6)
        if lo not in levels or hi not in levels:
            raise ValueError(
                f"coverage={coverage} needs the quantiles {lo} and {hi}; "
                f"levels are {self.quantile_levels.tolist()}"
            )
        return levels.index(lo), levels.index(hi)

    def band(
        self, coverage: float = 0.8, output: int = 0, *, centered: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of the middle ``coverage`` of the ICE curves at every grid value.

        ``coverage`` is 0.9, 0.8 or 0.5; ``centered`` uses the curves
        shifted to start at zero. Returns two arrays of shape (G,).
        """
        lo, hi = self._levels(coverage)
        q = self.centered_quantiles if centered else self.quantiles
        return q[lo, :, output], q[hi, :, output]

    def missing_band(
        self, coverage: float = 0.8, output: int = 0, *, centered: bool = False
    ) -> tuple[float, float]:
        """Bounds of the middle ``coverage`` of the predictions with the feature missing."""
        lo, hi = self._levels(coverage)
        q = self.centered_missing_quantiles if centered else self.missing_quantiles
        return float(q[lo, output]), float(q[hi, output])

    def effect_range(self, output: int = 0) -> float:
        """Range (max - min) of the partial dependence of ``output``."""
        pd = self.average[:, output]
        return float(pd.max() - pd.min())

    def heterogeneity(self, output: int = 0) -> float:
        """How much the ICE curves differ in shape: a sign of interactions.

        Every curve is shifted to mean zero over the grid; the result is the
        standard deviation of the shifted curves across rows, averaged over
        the grid (all rows, not only the curves kept). It is zero when the
        feature adds the same effect to every row.
        """
        return float(self.spread[output])

    def __repr__(self) -> str:
        return (
            f"FeatureEffect({self.feature!r}, {self.kind}, {len(self.grid)} grid values, "
            f"{len(self.values)} rows, {self.average.shape[1]} output(s))"
        )


@dataclass(frozen=True, repr=False)
class PartialDependence:
    """Effects of several features on the same sampled rows.

    Attributes
    ----------
    effects : tuple of FeatureEffect
        One per feature, in the order requested.
    predictions : ndarray of shape (n, k)
        Predictions of the sampled rows.
    rows : ndarray of shape (n,)
        Indices of the sampled rows in ``X``.
    ice_rows : ndarray of shape (m,)
        Rows whose ICE curves are kept (positions in ``rows``).
    output_names : ndarray or None
        Names of the ``k`` outputs (classes for classifiers), ``None`` for one
        output.
    metadata : dict
        ``response`` (the prediction explained), ``label`` (what it measures),
        ``output_label`` (that of the default output, the axis label of
        plots), ``default_output`` (the output plots
        draw by default: the positive class of a binary classifier),
        ``title``, ``subtitle``, ``grid_size``, ``percentiles``,
        ``n_samples`` (rows used), ``n_rows`` (rows of ``X``), ``n_ice``
        (curves kept), ``random_state`` and ``has_target``.
    """

    effects: tuple[FeatureEffect, ...]
    predictions: np.ndarray
    rows: np.ndarray
    ice_rows: np.ndarray
    output_names: np.ndarray | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        """Names of the features, in order."""
        return [e.feature for e in self.effects]

    def __getitem__(self, feature: str | int) -> FeatureEffect:
        if isinstance(feature, (int, np.integer)):
            return self.effects[int(feature)]
        for e in self.effects:
            if e.feature == feature:
                return e
        raise KeyError(f"no effect of {feature!r}; features are {self.feature_names}")

    def __len__(self) -> int:
        return len(self.effects)

    def __iter__(self) -> Any:
        return iter(self.effects)

    def output_index(self, output: Any = None) -> int:
        """Position of ``output`` (a name or an index; the default output if ``None``)."""
        k = self.predictions.shape[1]
        if output is None:
            return int(self.metadata.get("default_output", 0))
        names = [] if self.output_names is None else list(self.output_names)
        if output in names:
            return names.index(output)
        if isinstance(output, (int, np.integer)) and 0 <= int(output) < k:
            return int(output)
        raise ValueError(f"unknown output {output!r}; outputs are {names or list(range(k))}")

    def importance(self, output: Any = None) -> Importance:
        """Score the features by how much their partial dependence varies.

        The standard deviation of a numerical feature's partial dependence
        over the grid, and the range divided by 4 for a categorical one
        (Greenwell, Boehmke & McCarthy 2018): a feature whose partial
        dependence is flat scores zero. Like partial dependence it ignores
        interactions; :meth:`FeatureEffect.heterogeneity` measures those.

        Parameters
        ----------
        output : str or int, optional
            Output to score (default: ``metadata["default_output"]``).

        Returns
        -------
        Importance
            ``method="partial_dependence"``, one score per feature.
        """
        o = self.output_index(output)
        scores = []
        for e in self.effects:
            pd = e.average[:, o]
            scores.append((pd.max() - pd.min()) / 4 if e.kind == "categorical" else pd.std())
        values = np.asarray(scores, dtype=np.float64)
        label = self.metadata.get("label", "prediction")
        return Importance(
            method="partial_dependence",
            feature_names=np.asarray(self.feature_names, dtype=object),
            importances_mean=values,
            importances_std=np.zeros_like(values),
            importances=values[:, None],
            metadata={
                "label": f"spread of the partial dependence ({label})",
                "title": "Partial dependence importance",
                "subtitle": self.metadata.get("subtitle", ""),
            },
        )

    def to_html(
        self,
        path: Any = None,
        *,
        features: Any = None,
        output: Any = None,
        centered: bool = False,
        n_ice: int | None = None,
        title: str | None = None,
    ) -> str:
        """Return (and write to ``path``) an interactive page of the effects.

        The page needs no server, library or network: a list of every feature
        with search, sorting and importance bars; toggles for each curve (ICE,
        their middle 80%, partial dependence, ALE, conditional means), the
        output, centring and a shared vertical scale; a tooltip with every
        value under the cursor; light and dark colours. In a notebook the
        result displays the same view by itself.

        Parameters
        ----------
        path : str or path-like, optional
            File to write the page to.
        features : str, int or list of them, optional
            Features shown when the page opens (default: the 6 whose partial
            dependence varies most); every feature stays in the list.
        output : str, int or "all", optional
            Output shown when the page opens (see
            :func:`bamboo_forest.plotting.plot_partial_dependence`).
        centered : bool, default=False
            Open with centred ICE curves.
        n_ice : int, optional
            ICE curves the page holds per feature and output, at most those
            kept by :func:`partial_dependence` (default: 50, fewer when they
            would take more than about 4 MB as float32).
        title : str, optional
            Title of the page.

        Returns
        -------
        str
            The HTML page.
        """
        from bamboo_forest._widget import page_html

        text = page_html(
            self, title=title, features=features, output=output, centered=centered, n_ice=n_ice
        )
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def _repr_html_(self) -> str:
        from bamboo_forest._widget import widget_html

        return widget_html(self)

    def __repr__(self) -> str:
        rows = [
            f"PartialDependence({len(self.effects)} features, "
            f"{self.metadata.get('n_samples')} rows, {self.metadata.get('label')})"
        ]
        rows.extend(f"  {e!r}" for e in self.effects[:10])
        if len(self.effects) > 10:
            rows.append(f"  ... {len(self.effects) - 10} more")
        return "\n".join(rows)


def _features(model: Any, features: Any) -> list[int]:
    """Positions (among the core columns) of the requested features."""
    plain = [f for f in model._schema.features if not f.derived]
    by_name = {f.name: p for p, f in enumerate(plain)}
    by_source: dict[str, list[int]] = {}
    for p, f in enumerate(plain):
        by_source.setdefault(f.source, []).append(p)
    if features is None:
        return [p for p, f in enumerate(plain) if f.token is None and f.vector_index is None]
    if isinstance(features, (str, int, np.integer)):
        features = [features]
    if not isinstance(features, Sequence) and not isinstance(features, np.ndarray):
        raise TypeError("features must be a feature name or a list of names")
    out = []
    for name in features:
        if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
            if not 0 <= int(name) < len(plain):
                raise ValueError(f"feature index {name} out of range ({len(plain)} features)")
            out.append(int(name))
        elif name in by_name:
            out.append(by_name[name])
        elif name in by_source and len(by_source[name]) > 1:
            parts = [plain[p].name for p in by_source[name]]
            raise ValueError(f"column {name!r} has several features; pick one of {parts}")
        elif name in model._schema.texts:
            raise ValueError(
                f"column {name!r} is text: effects need numerical or categorical features"
            )
        else:
            raise ValueError(f"unknown feature {name!r}; features are {list(by_name)}")
    if len(set(out)) != len(out):
        raise ValueError("features are repeated")
    return out


def _label(est: Any, response: str) -> str:
    if response == "predict":
        if hasattr(est, "classes_"):
            return "probability"
        kind = est._model.kind
        if kind == "probreg":
            return "predicted mean"
        if kind == "rank":
            return "ranking score"
        return "prediction"
    if response == "raw":
        return _output_label(est)
    return {
        "params": "distribution parameter",
        "variance": "predicted variance",
        "score_samples": "anomaly score (lower: more anomalous)",
        "decision_function": "decision function (negative: anomaly)",
        "density": "density",
        "log_density": "log density",
    }.get(response, response)


def partial_dependence(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    features: str | int | Sequence[str | int] | None = None,
    response: str | None = None,
    grid_size: int = 30,
    percentiles: tuple[float, float] = (0.025, 0.975),
    n_samples: int | None = 2000,
    n_ice: int = 100,
    random_state: int = 0,
) -> PartialDependence:
    """Partial dependence, ICE curves, accumulated local effects and conditional means.

    Every feature runs over a grid of values: the quantiles of its column in
    ``X`` between ``percentiles`` (all its values when it has at most
    ``grid_size``), or its ``grid_size`` most frequent categories. The
    effects are computed on ``n_samples`` rows of ``X`` drawn without
    replacement (the grid on all of them). Each grid value costs one
    prediction of the sampled rows; ALE two more per feature.

    Partial dependence, the quantiles and spread of the ICE curves and the
    conditional means use every sampled row; only ``n_ice`` curves are kept,
    so memory grows with ``n_ice`` rather than ``n_samples``: about
    ``8 x features x (outputs x grid_size x (n_ice + 18) + n_samples)`` bytes.

    Compute effects on held-out data to see what the model does on new rows,
    and pass ``y`` to compare predictions with the targets.

    Parameters
    ----------
    model : fitted Bamboo Forest estimator
        Any model with predictions: random forests, boosters, rankers,
        probabilistic regressors, causal forests (treatment effects), survival
        forests (restricted mean survival times), isolation forests, density
        forests.
    X : array-like or DataFrame
        Rows to compute the effects on, in the format of the training data.
    y : array-like, optional
        Their targets (labels for classifiers): adds the mean target of the
        rows grouped by each feature's value. Needs ``response="predict"``
        and a model that is not a ranker.
    features : str, int or list of them, optional
        Features to vary, by name or position among the model's input
        features (default: every input column; a vector column's
        dimensions, ``emb[0]``, and text columns only when named; text
        columns cannot be varied).
    response : str, optional
        The prediction to explain: ``"predict"`` (default; class
        probabilities for classifiers, the mean for probabilistic
        regression), ``"raw"`` (log-odds or raw scores of boosters,
        distribution parameters of probabilistic regression), ``"params"``,
        ``"variance"``, ``"score_samples"`` / ``"decision_function"``
        (isolation forests, default ``"score_samples"``), ``"density"`` /
        ``"log_density"`` (density forests, default ``"log_density"``).
    grid_size : int, default=30
        Most grid values of a feature (at least 2).
    percentiles : (float, float), default=(0.025, 0.975)
        Quantile levels bounding the grid of a numerical feature, which keeps
        the sparse tails out.
    n_samples : int or None, default=2000
        Rows to compute the effects on (all rows if ``None``).
    n_ice : int, default=100
        ICE curves kept per feature, of rows drawn from the sample (the same
        rows for every feature); 0 keeps none.
    random_state : int, default=0
        Seed of the row sample (results do not depend on ``n_jobs``).

    Returns
    -------
    PartialDependence
        One :class:`FeatureEffect` per feature, with the sampled rows'
        predictions and what the effects were computed from.
    """
    est: Any = _check_model(model)
    if grid_size < 2:
        raise ValueError("grid_size must be >= 2")
    lower, upper = (float(p) for p in percentiles)
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 1")
    if n_samples is not None and n_samples < 1:
        raise ValueError("n_samples must be >= 1 or None")
    if n_ice < 0:
        raise ValueError("n_ice must be >= 0")
    if random_state < 0:
        raise ValueError("random_state must be a non-negative integer")
    n = n_rows(X)
    kind = est._model.kind
    response = response or _DEFAULT_RESPONSE.get(kind, "predict")
    positions = _features(est, features)
    target = None
    if y is not None:
        if response != "predict":
            raise ValueError(f"y is compared with response='predict' only, not {response!r}")
        target = _target(est, y, n)
    plain = [f for f in est._schema.features if not f.derived]
    rows, ice_rows, predictions, kt, levels, raw = est._model.feature_effects(
        est._columns(X),
        positions,
        response,
        target,
        int(grid_size),
        lower,
        upper,
        n if n_samples is None else int(n_samples),
        int(n_ice),
        int(random_state),
        _n_jobs(est),
    )
    quantile_levels = np.asarray(levels, dtype=np.float64)
    effects = []
    for p, d in zip(positions, raw, strict=True):
        info = plain[p]
        has_target = kt > 0
        effects.append(
            FeatureEffect(
                feature=info.name,
                kind="categorical" if d["categorical"] else "numerical",
                grid=d["grid"],
                categories=None if info.categories is None else list(info.categories),
                average=d["average"],
                quantile_levels=quantile_levels,
                quantiles=d["quantiles"],
                centered_quantiles=d["centered_quantiles"],
                spread=d["spread"],
                ice=d["ice"],
                ale=d["ale"],
                missing=d["missing"],
                missing_average=d["missing_average"],
                missing_quantiles=d["missing_quantiles"],
                centered_missing_quantiles=d["centered_missing_quantiles"],
                values=d["values"],
                counts=d["counts"].astype(np.int64),
                mean_prediction=d["mean_prediction"],
                mean_target=d["mean_target"] if has_target else None,
                missing_count=int(d["missing_count"]),
                missing_prediction=d["missing_prediction"],
                missing_target=d["missing_target"] if has_target else None,
            )
        )
    k = predictions.shape[1]
    names = _output_names(est, k)
    classes = getattr(est, "classes_", None)
    if response == "predict" and classes is not None and k == 1 and len(classes) == 2:
        names = np.asarray(classes[1:])  # boosters give the positive class only
    default = 1 if (classes is not None and k == 2 and response == "predict") else 0
    label = _label(est, response)
    of_class = classes is not None and names is not None and response == "predict"
    output_label = f"{label} of {names[default]}" if of_class else label
    used = len(rows)
    return PartialDependence(
        effects=tuple(effects),
        predictions=predictions,
        rows=rows.astype(np.int64),
        ice_rows=ice_rows.astype(np.int64),
        output_names=names,
        metadata={
            "response": response,
            "label": label,
            "output_label": output_label,
            "default_output": default,
            "title": "Feature effects",
            "subtitle": f"{type(est).__name__}, {label}, {used} of {n} rows",
            "grid_size": int(grid_size),
            "percentiles": (lower, upper),
            "n_samples": used,
            "n_rows": n,
            "n_ice": len(ice_rows),
            "random_state": int(random_state),
            "has_target": kt > 0,
        },
    )
