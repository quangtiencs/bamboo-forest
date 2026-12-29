"""Charts of feature importances, SHAP values, feature effects and training (needs matplotlib).

matplotlib is an optional dependency (``pip install bamboo_forest[plot]``),
imported when a function is called. Every function draws from the objects of
:mod:`bamboo_forest.importance` or :mod:`bamboo_forest.inspection` (or a
:class:`~bamboo_forest.TrainingHistory`), takes
``ax`` (draw into existing axes) or ``figsize`` (size of a new figure, in
inches), labels its axes with what the values measure, and returns the axes
it drew on (:func:`plot_partial_dependence_grid` and
:func:`plot_training_history` return the axes of every panel). Figures use
matplotlib's tight layout, so labels and colour bars fit.

>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np
>>> from bamboo_forest import RandomForestRegressor, importance, plotting
>>> rng = np.random.default_rng(0)
>>> X = rng.random((200, 3))
>>> model = RandomForestRegressor(n_estimators=10).fit(X, 4 * X[:, 0] + X[:, 1])
>>> ax = plotting.plot_importance(importance.mdi(model), figsize=(5, 3))
>>> ax.get_xlabel()
'mean decrease in impurity (share of the total split gain)'
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from bamboo_forest._history import TrainingHistory
from bamboo_forest._widget import MIN_GROUP, OUTPUT_COLORS
from bamboo_forest.importance import Importance, ShapExplanation
from bamboo_forest.inspection import FeatureEffect, PartialDependence

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "plot_importance",
    "plot_importance_comparison",
    "plot_partial_dependence",
    "plot_partial_dependence_grid",
    "plot_permutation",
    "plot_shap_dependence",
    "plot_shap_interactions",
    "plot_shap_summary",
    "plot_shap_waterfall",
    "plot_training_history",
]

#: Colours: one per method, and for positive / negative contributions.
METHOD_COLORS = {
    "mdi": "#2e7d32",
    "permutation": "#257de0",
    "shap": "#f47230",
    "partial_dependence": "#1565c0",
}
POSITIVE, NEGATIVE, NEUTRAL = "#c62828", "#1565c0", "#9e9e9e"
#: Training history: the training and validation series, the best iteration.
HISTORY_COLORS = {"train": "#1565c0", "validation": "#ef6c00", "best": "#191919"}
#: Points of categorical features, which have no colour scale.
CATEGORICAL = "#616161"
METHOD_NAMES = {
    "mdi": "Mean decrease in impurity",
    "permutation": "Permutation",
    "shap": "Mean |SHAP|",
    "partial_dependence": "Partial dependence",
}


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "bamboo_forest.plotting needs matplotlib: pip install bamboo_forest[plot]"
        ) from e
    return plt


def _axes(
    ax: Axes | None, figsize: tuple[float, float] | None, default: tuple[float, float]
) -> Axes:
    """Return the axes to draw on: ``ax``, or those of a new figure of ``figsize``."""
    plt = _pyplot()
    if ax is not None:
        if figsize is not None:
            _figure(ax).set_size_inches(*figsize)
        return ax
    _, new = plt.subplots(figsize=figsize or default)
    return new


def _figure(ax: Axes) -> Figure:
    """Return the figure ``ax`` belongs to."""
    return cast("Figure", ax.figure)


def _finish(ax: Axes) -> Axes:
    """Use the tight layout on the figure of ``ax`` and return ``ax``."""
    _figure(ax).set_layout_engine("tight")
    return ax


def _title(ax: Axes, title: str | None, r: Importance, note: str = "") -> None:
    """Title, then the subtitle and note of ``r`` wrapped to the figure width."""
    if title is None:
        width = max(30, int(_figure(ax).get_size_inches()[0] * 11))
        lines = [r.metadata.get("title", "Feature importance")]
        for extra in (r.metadata.get("subtitle", ""), note):
            lines += textwrap.wrap(extra, width) if extra else []
        title = "\n".join(lines)
    ax.set_title(title, loc="left")


def _height(n: int) -> tuple[float, float]:
    return (7.0, max(2.5, 0.32 * n + 1.3))


def _top(order: np.ndarray, top: int | None) -> np.ndarray:
    if top is not None and top < 1:
        raise ValueError("top must be >= 1")
    return order if top is None else order[:top]


def _check_importance(result: Any) -> Importance:
    if isinstance(result, ShapExplanation):
        return result.importance()
    if not isinstance(result, Importance):
        raise TypeError(f"expected an Importance or a ShapExplanation, got {type(result).__name__}")
    return result


def plot_importance(
    result: Importance | ShapExplanation,
    *,
    top: int | None = 20,
    error_bars: bool | None = None,
    color: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw importances as horizontal bars, the most important feature on top.

    Parameters
    ----------
    result : Importance or ShapExplanation
        Scores from :mod:`bamboo_forest.importance` (an explanation is drawn
        as its mean absolute SHAP values).
    top : int or None, default=20
        Number of features shown (all with ``None``).
    error_bars : bool, optional
        Draw one standard deviation of the draws as error bars. Default: for
        permutation importance only, whose repeats measure how stable the
        estimate is; the spread of MDI over trees (large for boosting, where
        each tree splits on few features) and of SHAP values over rows are
        not uncertainties.
    color : str, optional
        Bar colour (default: one per method).
    title : str, optional
        Title (default: the method and what it was computed on).
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    r = _check_importance(result)
    shown = _top(r.order(), top)[::-1]
    ax = _axes(ax, figsize, _height(len(shown)))
    if error_bars is None:
        error_bars = r.method == "permutation"
    values = r.importances_mean[shown]
    ax.barh(
        np.arange(len(shown)),
        values,
        xerr=r.importances_std[shown] if error_bars else None,
        color=color or METHOD_COLORS.get(r.method, NEUTRAL),
        error_kw={"ecolor": "#424242", "capsize": 2, "lw": 0.8},
        label=METHOD_NAMES.get(r.method, r.method),
    )
    ax.set_yticks(np.arange(len(shown)), [str(n) for n in r.feature_names[shown]])
    ax.axvline(0, color="#616161", lw=0.8)
    ax.set_xlabel(r.metadata.get("label", "importance"))
    _title(ax, title, r, "bars: ±1 standard deviation" if error_bars else "")
    ax.margins(y=0.01)
    if top is not None and len(r) > len(shown):
        ax.text(
            1.0,
            -0.08,
            f"{len(shown)} of {len(r)} features",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize="small",
            color="#616161",
        )
    return _finish(ax)


def plot_permutation(
    result: Importance,
    *,
    top: int | None = 20,
    color: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw box plots of the score drops of every permutation repeat.

    The spread shows how stable each importance is; a box straddling zero
    means shuffling the column did not hurt the model.

    Parameters
    ----------
    result : Importance
        Result of :func:`bamboo_forest.importance.permutation`.
    top : int or None, default=20
        Number of columns shown (all with ``None``).
    color : str, optional
        Box colour.
    title : str, optional
        Title (default: scoring, baseline score and repeats).
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    if not isinstance(result, Importance) or result.method != "permutation":
        raise TypeError("plot_permutation draws the result of importance.permutation")
    shown = _top(result.order(), top)[::-1]
    ax = _axes(ax, figsize, _height(len(shown)))
    boxes = ax.boxplot(
        [result.importances[i] for i in shown],
        orientation="horizontal",
        patch_artist=True,
        widths=0.6,
        medianprops={"color": "#212121"},
        flierprops={"markersize": 3},
    )
    for patch in boxes["boxes"]:
        patch.set_facecolor(color or METHOD_COLORS["permutation"])
        patch.set_alpha(0.75)
    ax.set_yticks(np.arange(1, len(shown) + 1), [str(n) for n in result.feature_names[shown]])
    ax.axvline(0, color="#616161", lw=0.8, ls="--", label="no effect")
    ax.set_xlabel(result.metadata["label"])
    _title(ax, title, result, "boxes: quartiles of the repeats")
    ax.legend(loc="lower right", frameon=False)
    return _finish(ax)


def plot_importance_comparison(
    results: Sequence[Importance | ShapExplanation],
    *,
    top: int | None = 15,
    labels: Sequence[str] | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw the importances of several methods side by side, each scaled to its maximum.

    Methods measure different things in different units, so each is divided
    by its largest importance: 1 marks the feature it ranks first. Features
    are ordered by the first result and must be named alike in every result
    (the model's features for MDI and SHAP, the input columns for
    permutation importance: they agree unless text, vector or geographic
    features are derived).

    Parameters
    ----------
    results : sequence of Importance or ShapExplanation
        Two or more results for the same model.
    top : int or None, default=15
        Number of features shown, by the ranking of the first result.
    labels : sequence of str, optional
        Legend entry of every result (default: method names, with the scoring
        of permutation importance).
    title : str, optional
        Title.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    rs = [_check_importance(r) for r in results]
    if len(rs) < 2:
        raise ValueError("compare at least two results")
    if labels is not None and len(labels) != len(rs):
        raise ValueError("labels needs one entry per result")
    first = rs[0]
    names = [str(n) for n in first.feature_names[_top(first.order(), top)]][::-1]
    lookup = [{str(n): i for i, n in enumerate(r.feature_names)} for r in rs]
    for r, idx in zip(rs, lookup, strict=True):
        missing = [n for n in names if n not in idx]
        if missing:
            raise ValueError(
                f"the {r.method} result has no feature {missing[0]!r}: compare results "
                "scored on the same features"
            )
    ax = _axes(ax, figsize, (7.0, max(2.8, 0.28 * len(names) * len(rs) + 1.4)))
    height = 0.8 / len(rs)
    y = np.arange(len(names))
    for j, (r, idx) in enumerate(zip(rs, lookup, strict=True)):
        scale = np.max(np.abs(r.importances_mean)) or 1.0
        values = np.array([r.importances_mean[idx[n]] for n in names]) / scale
        if labels is not None:
            label = labels[j]
        else:
            label = METHOD_NAMES.get(r.method, r.method)
            if r.method == "permutation":
                label += f" ({r.metadata['scoring']})"
        ax.barh(
            y + (len(rs) - 1 - j - (len(rs) - 1) / 2) * height,
            values,
            height=height,
            color=METHOD_COLORS.get(r.method) if labels is None else None,
            label=label,
        )
    ax.set_yticks(y, names)
    ax.axvline(0, color="#616161", lw=0.8)
    ax.set_xlabel("relative importance (1 = the method's most important feature)")
    ax.set_title(title or "Feature importance by method", loc="left")
    ax.legend(loc="lower right", frameon=False)
    return _finish(ax)


def _spread(values: np.ndarray, width: float, rng: np.random.Generator) -> np.ndarray:
    """Vertical offsets of a beeswarm row: wider where points are dense."""
    n = len(values)
    if n < 2:
        return np.zeros(n)
    lo, hi = np.min(values), np.max(values)
    bins = np.minimum(((values - lo) / ((hi - lo) or 1.0) * 60).astype(int), 59)
    counts = np.bincount(bins, minlength=60)
    density = counts[bins] / float(np.max(counts))
    return (rng.random(n) - 0.5) * 2 * width * np.sqrt(density)


def _scaled(column: np.ndarray) -> np.ndarray:
    """Feature values mapped to [0, 1] by their 5th and 95th percentiles."""
    finite = column[np.isfinite(column)]
    if len(finite) == 0:
        return np.full(len(column), np.nan)
    lo, hi = np.percentile(finite, [5, 95])
    if hi <= lo:
        lo, hi = np.min(finite), np.max(finite)
    if hi <= lo:
        return np.where(np.isfinite(column), 0.5, np.nan)
    return np.clip((column - lo) / (hi - lo), 0.0, 1.0)


def plot_shap_summary(
    explanation: ShapExplanation,
    *,
    output: Any = None,
    top: int | None = 20,
    max_points: int | None = 2000,
    cmap: str = "coolwarm",
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw a beeswarm of SHAP values: a row of points per feature, coloured by value.

    Each point is one row of the explanation: its horizontal position is the
    feature's contribution, its colour the feature's value (low to high, by
    the feature's 5th to 95th percentiles; grey when missing). Features are
    sorted by mean absolute SHAP value.

    Parameters
    ----------
    explanation : ShapExplanation
        Result of :func:`bamboo_forest.importance.shap`.
    output : str or int, optional
        Output to draw (a class or distribution parameter); required when the
        model has several.
    top : int or None, default=20
        Number of features shown (all with ``None``).
    max_points : int or None, default=2000
        Rows drawn at most (a fixed random subset beyond); ``None`` for all.
    cmap : str, default="coolwarm"
        Colour map of the feature values.
    title : str, optional
        Title.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    plt = _pyplot()
    values, _ = explanation.select(output)
    data = explanation.data
    rows = np.arange(len(values))
    rng = np.random.default_rng(0)
    if max_points is not None and len(rows) > max_points:
        rows = np.sort(rng.choice(len(rows), max_points, replace=False))
    order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")
    shown = _top(order, top)[::-1]
    ax = _axes(ax, figsize, (7.5, max(2.8, 0.36 * len(shown) + 1.4)))
    colormap = plt.get_cmap(cmap)
    categorical = explanation.metadata.get("categories", {})
    for pos, j in enumerate(shown):
        v = values[rows, j]
        y = pos + _spread(v, 0.38, rng)
        if str(explanation.feature_names[j]) in categorical:
            # Categories have no order: no colour scale.
            ax.scatter(v, y, s=7, color=CATEGORICAL, alpha=0.6, linewidths=0)
            continue
        c = _scaled(data[rows, j])
        known = np.isfinite(c)
        ax.scatter(v[~known], y[~known], s=7, color=NEUTRAL, alpha=0.6, linewidths=0)
        ax.scatter(
            v[known],
            y[known],
            s=7,
            c=c[known],
            cmap=colormap,
            vmin=0,
            vmax=1,
            alpha=0.8,
            linewidths=0,
            rasterized=len(rows) > 500,
        )
    ax.set_yticks(np.arange(len(shown)), [str(n) for n in explanation.feature_names[shown]])
    ax.axvline(0, color="#616161", lw=0.8)
    ax.set_ylim(-0.6, len(shown) - 0.4)
    unit = explanation.metadata.get("output_label", "raw output")
    ax.set_xlabel(f"SHAP value (contribution to the {unit})")
    k = explanation.output_index(output)
    which = "" if k is None else f", output {explanation._output_name(k)}"
    ax.set_title(title or f"SHAP values of {len(rows)} rows{which}", loc="left")
    scalar = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(0, 1))
    bar = _figure(ax).colorbar(scalar, ax=ax, ticks=[0, 1], aspect=40, pad=0.02)
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label("feature value (grey: missing; dark grey: categorical)")
    bar.outline.set_visible(False)
    return _finish(ax)


def _categorical_colors(
    ax: Axes, x: np.ndarray, y: np.ndarray, explanation: ShapExplanation, c: int
) -> None:
    """Scatter ``(x, y)`` with one colour per category of feature ``c`` and a legend."""
    name = str(explanation.feature_names[c])
    categories = explanation.metadata["categories"][name]
    codes = explanation.data[:, c]
    present = [k for k in range(len(categories)) if np.any(codes == k)]
    if len(present) > 10:
        raise ValueError(
            f"color_by: {name!r} has {len(present)} categories, too many to tell apart "
            "(at most 10); pass color_by=None or a numerical feature"
        )
    palette = _pyplot().get_cmap("tab10")
    missing = ~np.isfinite(codes)
    if missing.any():
        ax.scatter(
            x[missing], y[missing], s=8, color=NEUTRAL, alpha=0.6, linewidths=0, label="missing"
        )
    for i, k in enumerate(present):
        sel = codes == k
        ax.scatter(
            x[sel], y[sel], s=8, color=palette(i), alpha=0.7, linewidths=0, label=str(categories[k])
        )
    ax.legend(title=name, fontsize=8, title_fontsize=8, frameon=False, markerscale=2)


def _feature_index(explanation: ShapExplanation, feature: Any) -> int:
    names = [str(n) for n in explanation.feature_names]
    if isinstance(feature, str):
        if feature not in names:
            raise ValueError(f"unknown feature {feature!r}")
        return names.index(feature)
    j = int(feature)
    if not 0 <= j < len(names):
        raise ValueError(f"feature index {j} out of range")
    return j


def _strongest_interaction(explanation: ShapExplanation, j: int, output: Any) -> int | None:
    inter = explanation.interactions
    if inter is None:
        return None
    k = explanation.output_index(output)
    m = np.abs(inter if k is None else inter[..., k]).mean(axis=0)[j].copy()
    m[j] = -1.0
    best = int(np.argmax(m))
    return best if m[best] > 0 else None


def plot_shap_dependence(
    explanation: ShapExplanation,
    feature: str | int,
    *,
    output: Any = None,
    color_by: str | int | None = "auto",
    cmap: str = "coolwarm",
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw the SHAP value of a feature against its value, one point per row.

    The curve is the feature's effect on the prediction; vertical spread at
    a given value comes from interactions with other features, which the
    colour can show.

    Parameters
    ----------
    explanation : ShapExplanation
        Result of :func:`bamboo_forest.importance.shap`.
    feature : str or int
        Feature to draw (name or position in ``feature_names``).
    output : str or int, optional
        Output to draw; required when the model has several.
    color_by : str, int, "auto" or None, default="auto"
        Feature whose value colours the points (a colour scale for a numerical
        feature, one colour per category and a legend for a categorical one,
        at most 10 categories). ``"auto"`` picks the feature with the
        strongest SHAP interaction when the explanation holds interaction
        values, and no colour otherwise.
    cmap : str, default="coolwarm"
        Colour map.
    title : str, optional
        Title.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    plt = _pyplot()
    values, _ = explanation.select(output)
    j = _feature_index(explanation, feature)
    name = str(explanation.feature_names[j])
    if color_by == "auto":
        c = _strongest_interaction(explanation, j, output)
    elif color_by is None:
        c = None
    else:
        c = _feature_index(explanation, color_by)
    ax = _axes(ax, figsize, (6.5, 4.2))
    x = explanation.data[:, j]
    if c is None:
        ax.scatter(
            x, values[:, j], s=8, color=METHOD_COLORS["permutation"], alpha=0.6, linewidths=0
        )
    elif str(explanation.feature_names[c]) in explanation.metadata.get("categories", {}):
        _categorical_colors(ax, x, values[:, j], explanation, c)
    else:
        colors = _scaled(explanation.data[:, c])
        known = np.isfinite(colors)
        ax.scatter(x[~known], values[~known, j], s=8, color=NEUTRAL, alpha=0.6, linewidths=0)
        points = ax.scatter(
            x[known],
            values[known, j],
            s=8,
            c=colors[known],
            cmap=cmap,
            vmin=0,
            vmax=1,
            alpha=0.8,
            linewidths=0,
        )
        bar = _figure(ax).colorbar(points, ax=ax, ticks=[0, 1], aspect=30, pad=0.02)
        bar.ax.set_yticklabels(["low", "high"])
        bar.set_label(f"{explanation.feature_names[c]} (grey: missing)")
        bar.outline.set_visible(False)
    categories = explanation.metadata.get("categories", {}).get(name)
    if categories is not None and len(categories) <= 25:
        ax.set_xticks(
            np.arange(len(categories)),
            [str(v) for v in categories],
            rotation=45 if len(categories) > 6 else 0,
            ha="right" if len(categories) > 6 else "center",
        )
    ax.axhline(0, color="#616161", lw=0.8)
    unit = explanation.metadata.get("output_label", "raw output")
    ax.set_xlabel(name if categories is None else f"{name} (category)")
    ax.set_ylabel(f"SHAP value of {name}\n(contribution to the {unit})")
    k = explanation.output_index(output)
    which = "" if k is None else f", output {explanation._output_name(k)}"
    ax.set_title(title or f"Effect of {name}{which}", loc="left")
    plt.setp(ax.spines.values(), color="#9e9e9e")
    return _finish(ax)


def _format_value(v: float, categories: list[Any] | None) -> str:
    if not np.isfinite(v):
        return "missing"
    if categories is not None and 0 <= int(v) < len(categories):
        return str(categories[int(v)])
    if float(v).is_integer() and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.4g}"


def plot_shap_waterfall(
    explanation: ShapExplanation,
    row: int = 0,
    *,
    output: Any = None,
    top: int = 10,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw how one row's prediction builds up from the expected value, feature by feature.

    Bars start at the expected raw output and add each feature's
    contribution, the largest first; the remaining features are grouped.
    The last bar ends at the row's raw output.

    Parameters
    ----------
    explanation : ShapExplanation
        Result of :func:`bamboo_forest.importance.shap`.
    row : int, default=0
        Row of the explanation to draw.
    output : str or int, optional
        Output to draw; required when the model has several.
    top : int, default=10
        Number of features drawn individually.
    title : str, optional
        Title.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    if top < 1:
        raise ValueError("top must be >= 1")
    values, base = explanation.select(output)
    if not -len(values) <= row < len(values):
        raise IndexError(f"row {row} out of range ({len(values)} rows)")
    phi, start = values[row], float(base[row])
    order = np.argsort(-np.abs(phi), kind="stable")
    keep, rest = order[:top], order[top:]
    categories = explanation.metadata.get("categories", {})
    names = [str(n) for n in explanation.feature_names]
    labels = [
        f"{names[j]} = {_format_value(explanation.data[row, j], categories.get(names[j]))}"
        for j in keep
    ]
    steps = list(phi[keep])
    if len(rest):
        labels.append(f"{len(rest)} other features")
        steps.append(float(phi[rest].sum()))
    n = len(steps)
    ax = _axes(ax, figsize, (7.5, max(2.8, 0.38 * n + 1.6)))
    left = start
    positions = np.arange(n)[::-1]
    ends = start + np.cumsum([0.0, *steps])
    lo, hi = float(ends.min()), float(ends.max())
    span = max(hi - lo, 1e-12)
    for y, step in zip(positions, steps, strict=True):
        ax.barh(y, step, left=left, color=POSITIVE if step >= 0 else NEGATIVE, height=0.6)
        ax.text(
            left + step + (0.01 if step >= 0 else -0.01) * span,
            float(y),
            f"{step:+.3g}",
            va="center",
            ha="left" if step >= 0 else "right",
            fontsize="small",
        )
        left += step
    ax.set_yticks(positions, labels)
    ax.axvline(start, color="#616161", lw=0.8, ls="--")
    ax.axvline(left, color="#212121", lw=0.8)
    unit = explanation.metadata.get("output_label", "raw output")
    ax.set_xlabel(f"{unit}: expected value {start:.4g} (dashed) → this row {left:.4g} (solid)")
    ax.set_xlim(lo - 0.2 * span, hi + 0.2 * span)
    k = explanation.output_index(output)
    which = "" if k is None else f", output {explanation._output_name(k)}"
    ax.set_title(
        title or f"Contributions to row {row}{which} (red: raises, blue: lowers)", loc="left"
    )
    return _finish(ax)


def plot_shap_interactions(
    explanation: ShapExplanation,
    *,
    output: Any = None,
    top: int | None = 10,
    cmap: str = "magma_r",
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw a heat map of mean absolute SHAP interaction values between features.

    Off-diagonal cells are the mean absolute interaction of two features
    (both halves of the symmetric matrix together), the diagonal their main
    effects.

    Parameters
    ----------
    explanation : ShapExplanation
        Result of :func:`bamboo_forest.importance.shap` with
        ``interactions=True``.
    output : str or int, optional
        Output to draw; required when the model has several.
    top : int or None, default=10
        Number of features shown, by mean absolute SHAP value.
    cmap : str, default="magma_r"
        Colour map.
    title : str, optional
        Title.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
    """
    if explanation.interactions is None:
        raise ValueError("compute the explanation with importance.shap(..., interactions=True)")
    k = explanation.output_index(output)
    inter = explanation.interactions if k is None else explanation.interactions[..., k]
    m = np.abs(inter).mean(axis=0)
    m = m + m.T - np.diag(np.diag(m))
    values, _ = explanation.select(output)
    shown = _top(np.argsort(-np.abs(values).mean(axis=0), kind="stable"), top)
    sub = m[np.ix_(shown, shown)]
    names = [str(explanation.feature_names[j]) for j in shown]
    size = 0.55 * len(shown) + 2.5
    ax = _axes(ax, figsize, (size + 1.2, size))
    image = ax.imshow(sub, cmap=cmap)
    ax.set_xticks(np.arange(len(shown)), names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(shown)), names)
    threshold = sub.max() / 2 if sub.size else 0.0
    if len(shown) <= 12:
        for a in range(len(shown)):
            for b in range(len(shown)):
                ax.text(
                    b,
                    a,
                    f"{sub[a, b]:.2g}",
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    color="white" if sub[a, b] > threshold else "black",
                )
    unit = explanation.metadata.get("output_label", "raw output")
    bar = _figure(ax).colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label(f"mean |SHAP interaction| ({unit})")
    which = "" if k is None else f", output {explanation._output_name(k)}"
    ax.set_title(title or f"SHAP interactions (diagonal: main effects){which}", loc="left")
    return _finish(ax)


#: Colours of the feature-effect curves (each also has its own line style).
EFFECT_COLORS = {
    "ice": "#9e9e9e",
    "band": "#90caf9",
    "partial_dependence": "#1565c0",
    "ale": "#d81b60",
    "conditional": "#ef6c00",
    "target": "#191919",
}


def _check_effects(result: Any) -> PartialDependence:
    if not isinstance(result, PartialDependence):
        raise TypeError(
            f"expected a PartialDependence (inspection.partial_dependence), "
            f"got {type(result).__name__}"
        )
    return result


def _effect_outputs(result: PartialDependence, output: Any) -> list[int]:
    """Return the outputs to draw.

    ``"all"``: every output. By default, every class of a multi-class model,
    or its most likely classes (highest mean probability over the rows) when
    it has more than there are colours; else one output.
    """
    k = result.predictions.shape[1]
    many = output is None and k > 2 and result.metadata.get("response") == "predict"
    limit = len(OUTPUT_COLORS)
    if output == "all" and k > limit:
        raise ValueError(
            f"the model has {k} outputs, too many to tell apart (at most {limit}); "
            "pass output=<name or index>, or output=None for the most likely classes"
        )
    if output == "all" or many:
        if k <= limit:
            return list(range(k))
        likely = np.argsort(-result.predictions.mean(axis=0), kind="stable")[:limit]
        return sorted(likely.tolist())
    return [result.output_index(output)]


def _outputs_title(result: PartialDependence, outputs: list[int]) -> str:
    """Legend title of the outputs drawn together."""
    kind = "class" if result.metadata.get("response") == "predict" else "output"
    k = result.predictions.shape[1]
    if len(outputs) < k:
        return f"{kind} ({len(outputs)} most likely of {k})"
    return kind


def _output_text(result: PartialDependence, o: int) -> str:
    names = result.output_names
    return str(o) if names is None else str(names[o])


def _effect_axes(ax: Axes, side: bool) -> tuple[Axes, Axes | None]:
    """Histogram axes below ``ax`` and, if ``side``, missing-value axes to its right."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    side_ax = divider.append_axes("right", size="9%", pad=0.08, sharey=ax) if side else None
    hist = divider.append_axes("bottom", size="28%", pad=0.08, sharex=ax)
    if side_ax is not None:
        # Keep the histogram as wide as the curves.
        divider.append_axes("right", size="9%", pad=0.08).set_visible(False)
    return hist, side_ax


#: Longest category label drawn in full; longer ones lose their middle to an ellipsis.
_MAX_LABEL = 14


def _category_ticks(ax: Axes, x: np.ndarray, labels: list[str]) -> None:
    """Label the categories along ``ax``, every one if they fit, else every n-th."""
    # Cut in the middle: names often share a prefix and differ at the end.
    head = (_MAX_LABEL - 1) // 2
    tail = _MAX_LABEL - 1 - head
    short = [s if len(s) <= _MAX_LABEL else f"{s[:head]}…{s[-tail:]}" for s in labels]
    fig = _figure(ax)
    width = fig.get_size_inches()[0] * ax.get_position().width  # inches
    longest = max((len(s) for s in short), default=0)
    rotate = len(short) > 5 or longest > 8
    # A rotated label needs about one line of text; an upright one its length.
    per_label = 0.16 if rotate else 0.075 * longest + 0.1
    step = max(1, int(np.ceil(len(short) * per_label / max(width, 0.1))))
    shown = np.arange(0, len(short), step)
    ax.set_xticks(
        x[shown],
        [short[i] for i in shown],
        rotation=(90 if len(short) > 12 else 45) if rotate else 0,
        ha=("center" if len(short) > 12 else "right") if rotate else "center",
        fontsize="small" if len(short) > 12 else None,
    )
    ax.set_xlim(-0.6, len(x) - 0.4)


def _draw_effect(
    ax: Axes,
    result: PartialDependence,
    e: FeatureEffect,
    *,
    outputs: list[int],
    ice: bool,
    n_ice: int,
    centered: bool,
    ale: bool,
    conditional: bool,
    show_missing: bool | None,
    legend: bool,
) -> None:
    """Draw the effects of ``e`` into ``ax`` (adds histogram and missing-value axes)."""
    plt = _pyplot()
    single = len(outputs) == 1
    o = outputs[0]
    # A column with one grid value is drawn as points, like categories.
    categorical = e.kind == "categorical" or len(e.grid) == 1
    x = np.arange(len(e.grid)) if categorical else e.grid
    side = e.missing_count > 0 if show_missing is None else show_missing
    hist, side_ax = _effect_axes(ax, side)
    if single:
        pd = e.average[:, o] - (e.average[0, o] if centered else 0.0)
        lo, hi = e.band(0.8, o, centered=centered)
        if categorical:
            ax.vlines(
                x, lo, hi, color=EFFECT_COLORS["band"], lw=7, label="middle 80% of ICE curves"
            )
            ax.plot(
                x,
                pd,
                "D",
                color=EFFECT_COLORS["partial_dependence"],
                ms=7,
                label="partial dependence",
            )
        else:
            # The kept curves are a random sample of the rows: take the first ones.
            curves = e.ice[:n_ice, :, o]
            if ice and len(curves):
                shifted = curves - (curves[:, :1] if centered else 0.0)
                ax.plot(x, shifted.T, color=EFFECT_COLORS["ice"], lw=0.6, alpha=0.3)
                ax.plot(
                    [], [], color=EFFECT_COLORS["ice"], lw=0.8, label=f"ICE ({len(curves)} rows)"
                )
            ax.fill_between(
                x,
                lo,
                hi,
                color=EFFECT_COLORS["band"],
                alpha=0.45,
                lw=0,
                label="middle 80% of ICE curves",
            )
            ax.plot(
                x, pd, color=EFFECT_COLORS["partial_dependence"], lw=2.5, label="partial dependence"
            )
            if ale and e.ale is not None:
                a = e.ale[:, o] - (e.ale[0, o] if centered else 0.0)
                ax.plot(
                    x,
                    a,
                    color=EFFECT_COLORS["ale"],
                    lw=1.8,
                    ls="-.",
                    label="accumulated local effects",
                )
        if conditional and not centered:
            enough = e.counts >= MIN_GROUP
            near = "in category" if e.kind == "categorical" else "near x"
            ax.plot(
                x[enough],
                e.mean_prediction[enough, o],
                "_" if categorical else "--",
                color=EFFECT_COLORS["conditional"],
                lw=1.5,
                ms=16,
                mew=2.2,
                label=f"mean prediction of rows {near}",
            )
            if e.mean_target is not None:
                ax.plot(
                    x[enough],
                    e.mean_target[enough, o],
                    "o",
                    color=EFFECT_COLORS["target"],
                    ms=4,
                    label=f"mean target of rows {near}",
                )
    else:
        for c, out in enumerate(outputs):
            pd = e.average[:, out] - (e.average[0, out] if centered else 0.0)
            ax.plot(
                x,
                pd,
                "D-" if categorical else "-",
                color=OUTPUT_COLORS[c],
                lw=2,
                ms=5,
                label=_output_text(result, out),
            )
    if side_ax is not None:
        if single:
            lo, hi = e.missing_band(0.8, o, centered=centered)
            mean = e.missing_average[o] - (e.average[0, o] if centered else 0.0)
            side_ax.vlines([0], [lo], [hi], color=EFFECT_COLORS["band"], lw=7)
            side_ax.plot([0], [mean], "D", color=EFFECT_COLORS["partial_dependence"], ms=7)
            if conditional and not centered and e.missing_count >= MIN_GROUP:
                side_ax.plot(
                    [0],
                    [e.missing_prediction[o]],
                    "_",
                    color=EFFECT_COLORS["conditional"],
                    ms=16,
                    mew=2.2,
                )
                if e.missing_target is not None:
                    side_ax.plot(
                        [0], [e.missing_target[o]], "o", color=EFFECT_COLORS["target"], ms=4
                    )
        else:
            for c, out in enumerate(outputs):
                mean = e.missing_average[out] - (e.average[0, out] if centered else 0.0)
                side_ax.plot([0], [mean], "D", color=OUTPUT_COLORS[c], ms=5)
        share = e.missing_count / max(len(e.values), 1)
        side_ax.set_xlim(-0.8, 0.8)
        side_ax.set_xticks([0], ["missing"], fontsize="small")
        side_ax.set_xlabel(f"{share:.0%}", fontsize="small")
        side_ax.tick_params(labelleft=False, length=0)
        side_ax.grid(axis="y", alpha=0.3)
        plt.setp(side_ax.spines.values(), color="#9e9e9e")

    # Distribution of the feature in the sampled rows.
    color = "#bdbdbd"
    if categorical:
        hist.bar(x, e.counts, color=color, width=0.7)
        _category_ticks(hist, x, e.grid_labels())
    else:
        known = e.values[np.isfinite(e.values)]
        hist.hist(np.clip(known, x[0], x[-1]), bins=min(40, max(len(x), 10)), color=color)
        hist.set_xlim(float(x[0]), float(x[-1]))
    hist.set_ylabel("rows", fontsize="small")
    hist.set_xlabel(f"{e.feature} (category)" if e.kind == "categorical" else e.feature)
    hist.tick_params(axis="y", labelsize="small")
    plt.setp(hist.spines.values(), color="#9e9e9e")
    ax.tick_params(labelbottom=False)
    ax.grid(alpha=0.3)
    plt.setp(ax.spines.values(), color="#9e9e9e")

    label = result.metadata.get("label", "prediction")
    unit = result.metadata.get("output_label", label) if single else label
    if single and o != result.output_index(None):
        unit = f"{label} of {_output_text(result, o)}"
    if centered:
        first = e.grid_labels()[0]
        ax.set_ylabel(f"change in {unit}\nfrom {e.feature} = {first}")
    else:
        ax.set_ylabel(unit)
    ax.set_title(e.feature, loc="left", fontweight="bold")
    if single:
        ax.set_title(
            f"range {e.effect_range(o):.3g} · ICE spread {e.heterogeneity(o):.3g}",
            loc="right",
            fontsize="small",
            color="#666666",
        )
    if legend:
        title = None if single else _outputs_title(result, outputs)
        ax.legend(fontsize="small", framealpha=0.85, loc="best", title=title)


def plot_partial_dependence(
    result: PartialDependence,
    feature: str | int,
    *,
    output: Any = None,
    ice: bool = True,
    n_ice: int = 100,
    centered: bool = False,
    ale: bool = True,
    conditional: bool = True,
    show_missing: bool | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Draw how the prediction changes with one feature.

    The panel shows, against the feature's value:

    * thin grey lines: ICE curves of ``n_ice`` rows, each the prediction of
      one row as the feature varies;
    * the shaded band: the middle 80% of all ICE curves (wide or crossing
      curves mean the feature interacts with others);
    * the thick blue line: partial dependence, the mean of the ICE curves;
    * the dash-dotted line: accumulated local effects, which only use rows
      near each value; where it leaves the partial dependence, the model is
      extrapolating to unrealistic rows (correlated features);
    * the dashed orange line: mean prediction of the rows whose value is near
      each grid value, and black dots their mean target (when ``y`` was given);
      a gap between the two shows where the model is biased;
    * below, a histogram of the feature in the sampled rows (values beyond the
      grid are counted at its ends); on the right, when the feature has
      missing values, the same marks with the feature missing.

    Categorical features show diamonds (partial dependence), bars (middle 80%
    of ICE), dashes (mean prediction) and dots (mean target) per category.
    When all outputs are drawn (``output="all"``, the default for multi-class
    probabilities), each output has its partial dependence in its own colour.

    Parameters
    ----------
    result : PartialDependence
        Result of :func:`bamboo_forest.inspection.partial_dependence`.
    feature : str or int
        Feature to draw (name or position in ``result``).
    output : str, int or "all", optional
        Output to draw (a class name for classifiers); default: the
        positive class of a binary classifier, every class of a multi-class
        one (the 8 most likely when there are more), the only output
        otherwise.
    ice : bool, default=True
        Draw individual ICE curves (numerical features).
    n_ice : int, default=100
        Number of ICE curves drawn, at most those kept by
        :func:`~bamboo_forest.inspection.partial_dependence` (its ``n_ice``).
    centered : bool, default=False
        Shift every curve to start at zero at the first grid value
        (c-ICE): differences in shape, hence interactions, stand out.
        Conditional means are not drawn then.
    ale : bool, default=True
        Draw accumulated local effects (numerical features).
    conditional : bool, default=True
        Draw the mean prediction (and mean target) of the rows near each
        grid value, for groups of at least 5 rows.
    show_missing : bool, optional
        Draw the predictions with the feature missing; default: when the
        sampled rows have missing values.
    title : str, optional
        Title (default: the feature name, with the effect range and ICE
        spread of :class:`~bamboo_forest.inspection.FeatureEffect`).
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure otherwise. A histogram (and a
        missing-value panel) is appended to it.
    figsize : (float, float), optional
        Figure size in inches.

    Returns
    -------
    matplotlib Axes
        The axes of the curves.
    """
    result = _check_effects(result)
    if n_ice < 0:
        raise ValueError("n_ice must be >= 0")
    e = result[feature]
    ax = _axes(ax, figsize, (7.0, 5.0))
    _draw_effect(
        ax,
        result,
        e,
        outputs=_effect_outputs(result, output),
        ice=ice,
        n_ice=n_ice,
        centered=centered,
        ale=ale,
        conditional=conditional,
        show_missing=show_missing,
        legend=True,
    )
    if title is not None:
        ax.set_title(title, loc="left", fontweight="bold")
    return _finish(ax)


def plot_partial_dependence_grid(
    result: PartialDependence,
    features: Sequence[str | int] | None = None,
    *,
    top: int | None = 9,
    ncols: int = 3,
    output: Any = None,
    ice: bool = True,
    n_ice: int = 50,
    centered: bool = False,
    ale: bool = True,
    conditional: bool = True,
    sharey: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw the effects of several features, one panel each.

    Each panel is drawn as by :func:`plot_partial_dependence`; one legend
    below the panels explains them all. With ``sharey`` every panel has the same vertical
    scale, so the size of the effects can be compared across features.

    Parameters
    ----------
    result : PartialDependence
        Result of :func:`bamboo_forest.inspection.partial_dependence`.
    features : list of str or int, optional
        Features to draw, in order; default: the features of ``result``,
        ordered by :meth:`~bamboo_forest.inspection.PartialDependence.importance`.
    top : int or None, default=9
        Draw only the first ``top`` features (``None``: all of them; the
        figure grows by one row of panels per ``ncols`` features).
    ncols : int, default=3
        Panels per row.
    output : str, int or "all", optional
        Output to draw (see :func:`plot_partial_dependence`).
    ice, n_ice, centered, ale, conditional
        As in :func:`plot_partial_dependence` (``n_ice`` defaults to 50).
    sharey : bool, default=True
        Use the same vertical range in every panel.
    title : str, optional
        Figure title (default: what the effects were computed on).
    figsize : (float, float), optional
        Figure size in inches (default: 4.8 x 4.2 per panel).

    Returns
    -------
    ndarray of matplotlib Axes
        The axes of the curves, one per feature.
    """
    plt = _pyplot()
    result = _check_effects(result)
    if ncols < 1:
        raise ValueError("ncols must be >= 1")
    outputs = _effect_outputs(result, output)
    if features is None:
        # Order by the importance summed over the outputs drawn.
        score = sum(result.importance(o).importances_mean for o in outputs)
        order = np.argsort(-np.asarray(score), kind="stable")
        chosen = [result.effects[i] for i in _top(order, top)]
    else:
        chosen = [result[features[i]] for i in _top(np.arange(len(features)), top)]
    if not chosen:
        raise ValueError("no feature to draw")
    ncols = min(ncols, len(chosen))
    nrows = -(-len(chosen) // ncols)
    fig, grid = plt.subplots(
        nrows, ncols, figsize=figsize or (4.8 * ncols, 4.2 * nrows), squeeze=False
    )
    axes = []
    for i, cell in enumerate(grid.flat):
        if i >= len(chosen):
            cell.set_visible(False)
            continue
        _draw_effect(
            cell,
            result,
            chosen[i],
            outputs=outputs,
            ice=ice,
            n_ice=n_ice,
            centered=centered,
            ale=ale,
            conditional=conditional,
            show_missing=None,
            legend=False,
        )
        axes.append(cell)
    if sharey:
        lows, highs = zip(*(a.get_ylim() for a in axes), strict=True)
        for a in axes:
            a.set_ylim(min(lows), max(highs))
    width = max(40, int(fig.get_size_inches()[0] * 11))
    note = result.metadata.get("subtitle", "")
    if len(chosen) < len(result):
        how = "with the most varying partial dependence" if features is None else "first"
        note += f"; the {len(chosen)} features {how} of {len(result)}"
    subtitle = textwrap.wrap(note, width)
    head = title or "\n".join([result.metadata.get("title", "Feature effects"), *subtitle])
    fig.suptitle(head, x=0.01, ha="left")
    # One legend for every panel, below them (the tight layout leaves room).
    # Every entry once, from every panel (a categorical panel has no ICE lines).
    entries: dict[str, Any] = {}
    for a in axes:
        for handle, text in zip(*a.get_legend_handles_labels(), strict=True):
            entries.setdefault(text, handle)
    labels = list(entries)
    handles = list(entries.values())
    columns = min(len(labels), 3)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncols=columns,
        fontsize="small",
        frameon=False,
        title=None if len(outputs) == 1 else _outputs_title(result, outputs),
    )
    lines = -(-len(labels) // max(columns, 1)) + (len(outputs) > 1)
    bottom = min(0.3, (0.22 * lines + 0.15) / fig.get_size_inches()[1])
    fig.set_layout_engine("tight", rect=(0, bottom, 1, 1))
    return np.asarray(axes, dtype=object)


def _direction(higher: bool) -> str:
    return "higher is better" if higher else "lower is better"


def plot_training_history(
    model: Any,
    *,
    title: str | None = None,
    ax: Axes | Sequence[Axes] | None = None,
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Loss and eval metrics of a boosting model after each iteration.

    The first panel shows the loss on the training rows and, with validation
    data (``eval_set``), on those rows: a validation loss that rises while
    the training loss falls is overfitting. Each eval metric that is not the
    loss (``eval_metric="auc"`` for a classifier) gets a panel of its own, on
    its own scale. When early stopping (or an ``early_stopping`` function)
    stopped training, a dashed line marks the iteration whose trees the model
    keeps and a grey band the rounds grown after it.

    Parameters
    ----------
    model : fitted booster or TrainingHistory
        A :class:`~bamboo_forest.BoostRegressor`,
        :class:`~bamboo_forest.BoostClassifier`,
        :class:`~bamboo_forest.BoostRanker` or
        :class:`~bamboo_forest.ProbabilisticRegressor`, or its
        ``training_history_``.
    title : str, optional
        Title (default: ``"Training history"`` and the estimator).
    ax : matplotlib Axes or sequence of them, optional
        Axes to draw into, one per panel (the loss, then each eval metric that
        is not the loss); a new figure if ``None``.
    figsize : (float, float), optional
        Size of the figure in inches.

    Returns
    -------
    ndarray of matplotlib Axes
        The axes of the panels: the loss, then the eval metrics drawn.
    """
    plt = _pyplot()
    history = model if isinstance(model, TrainingHistory) else model.training_history_
    if history.loss is None or len(history.train_loss) == 0:
        raise ValueError("no training history: the model was saved by Bamboo Forest 0.4 or earlier")
    higher = dict(zip(history.metrics, history.metrics_higher_is_better, strict=True))
    panels = [m for m in history.metrics if m != history.loss]
    n_panels = 1 + len(panels)
    if ax is None:
        fig, grid = plt.subplots(
            1,
            n_panels,
            figsize=figsize or (min(5.6, 15.0 / n_panels) * n_panels, 4.0),
            squeeze=False,
        )
        axes = list(grid.flat)
    else:
        axes = [ax] if not isinstance(ax, Sequence) else list(ax)
        if len(axes) != n_panels:
            raise ValueError(f"ax must hold {n_panels} axes (one per panel), got {len(axes)}")
        fig = _figure(axes[0])
        if figsize is not None:
            fig.set_size_inches(*figsize)
    n = history.n_iterations
    best = history.best_iteration
    colors = HISTORY_COLORS
    # The series whose best iteration the model keeps: the first eval metric.
    chooser = history.metric

    def best_marks(a: Axes, series: np.ndarray | None) -> None:
        if best is None or best >= n:
            return
        if best + 1 < n:
            a.axvspan(best + 1, n, color="#9e9e9e", alpha=0.15, lw=0, label="rounds after the best")
        a.axvline(
            best + 1,
            color=colors["best"],
            ls="--",
            lw=1,
            label=f"best iteration ({best + 1} trees kept)",
        )
        if series is not None and best < len(series):
            a.plot(
                [best + 1],
                [series[best]],
                "o",
                color=colors["validation"],
                ms=6,
                mec="white",
                mew=1.5,
            )

    def x_of(v: np.ndarray) -> np.ndarray:
        return np.arange(1, len(v) + 1)

    loss_ax = axes[0]
    loss_ax.plot(
        x_of(history.train_loss), history.train_loss, color=colors["train"], lw=2, label="training"
    )
    if history.validation_loss is not None:
        loss_ax.plot(
            x_of(history.validation_loss),
            history.validation_loss,
            color=colors["validation"],
            lw=2,
            label="validation",
        )
    best_marks(loss_ax, history.validation_loss if chooser == history.loss else None)
    loss_ax.set_ylabel(f"{history.loss} ({_direction(history.loss_higher_is_better)})")
    for name, metric_ax in zip(panels, axes[1:], strict=True):
        values = history.validation_metrics[name]
        metric_ax.plot(
            x_of(values), values, color=colors["validation"], lw=2, label=f"validation {name}"
        )
        best_marks(metric_ax, values if name == chooser else None)
        metric_ax.set_ylabel(f"{name} ({_direction(higher[name])})")
        note = " (chooses the best iteration)" if name == chooser else ""
        metric_ax.set_title(f"Eval metric{note}", loc="left", fontsize="medium")
    if panels:
        note = " (chooses the best iteration)" if chooser == history.loss else ""
        loss_ax.set_title(f"Loss{note}", loc="left", fontsize="medium")
    for a in axes:
        a.set_xlabel("iteration (trees)")
        a.set_xlim(0.5, n + 0.5)
        a.grid(alpha=0.3)
        a.legend(fontsize="small", frameon=False)
    if title is None:
        what = history.metadata.get("subtitle", "")
        note = f", best iteration {best + 1} of {n}" if best is not None else f", {n} iterations"
        title = f"{history.metadata.get('title', 'Training history')}\n{what}{note}"
    if panels:
        fig.suptitle(title, x=0.01, ha="left")
    else:
        loss_ax.set_title(title, loc="left")
    fig.set_layout_engine("tight")
    return np.asarray(axes, dtype=object)
