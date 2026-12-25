"""bamboo_forest.plotting: every chart draws, labels itself and uses the tight layout."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.layout_engine import TightLayoutEngine  # noqa: E402

import bamboo_forest  # noqa: E402
from bamboo_forest import importance, inspection, plotting  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fitted() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "income": rng.random(n) * 10,
            "age": rng.random(n) * 60 + 20,
            "region": rng.choice(["north", "south", "east"], n),
            "noise": rng.random(n),
        }
    )
    y = df["income"] * 0.5 + (df["region"] == "south") * 2 + np.where(df["age"] > 50, 1.0, 0.0)
    model = bamboo_forest.BoostRegressor(n_estimators=40).fit(df, y)
    return {
        "df": df,
        "y": y.to_numpy(),
        "model": model,
        "mdi": importance.mdi(model),
        "perm": importance.permutation(model, df, y, n_repeats=3),
        "shap": importance.shap(model, df.iloc[:120], interactions=True),
    }


def _check(ax: Any, figsize: tuple[float, float] | None = None) -> None:
    fig = ax.figure
    assert isinstance(fig.get_layout_engine(), TightLayoutEngine)
    assert ax.get_title(loc="left")
    if figsize is not None:
        np.testing.assert_allclose(fig.get_size_inches(), figsize)
    fig.canvas.draw()  # the layout and every artist render


@pytest.mark.parametrize("key", ["mdi", "perm", "shap"])
def test_plot_importance(fitted, key):
    ax: Any = plotting.plot_importance(fitted[key], figsize=(6, 3.5))
    _check(ax, (6, 3.5))
    result = fitted[key] if key != "shap" else fitted[key].importance()
    assert ax.get_xlabel() == result.metadata["label"]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[-1] == result.feature_names[result.order()[0]]  # most important on top
    has_error_bars = any(len(c.get_segments()) for c in ax.collections)
    assert has_error_bars == (key == "perm")


def test_plot_importance_top_and_existing_axes(fitted):
    _, axes = plt.subplots(1, 2)
    ax = plotting.plot_importance(fitted["perm"], top=2, ax=axes[1], title="Custom")
    assert ax is axes[1]
    assert ax.get_title(loc="left") == "Custom"
    assert len(ax.get_yticklabels()) == 2
    assert any("2 of 4 features" in t.get_text() for t in ax.texts)
    _check(ax)
    with pytest.raises(ValueError, match="top"):
        plotting.plot_importance(fitted["mdi"], top=0)
    with pytest.raises(TypeError, match="Importance"):
        plotting.plot_importance(np.zeros(3))  # ty: ignore[invalid-argument-type]


def test_plot_permutation(fitted):
    ax = plotting.plot_permutation(fitted["perm"], figsize=(5, 3))
    _check(ax, (5, 3))
    assert "decrease in r2" in ax.get_xlabel()
    assert "Permutation importance" in ax.get_title(loc="left")
    assert ax.get_legend() is not None
    with pytest.raises(TypeError, match=r"importance\.permutation"):
        plotting.plot_permutation(fitted["mdi"])


def test_plot_importance_comparison(fitted):
    ax: Any = plotting.plot_importance_comparison(
        [fitted["perm"], fitted["mdi"], fitted["shap"]], figsize=(6, 5)
    )
    _check(ax, (6, 5))
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["Permutation (r2)", "Mean decrease in impurity", "Mean |SHAP|"]
    assert "relative importance" in ax.get_xlabel()
    widths = [p.get_width() for p in ax.patches]
    assert max(widths) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least two"):
        plotting.plot_importance_comparison([fitted["mdi"]])
    with pytest.raises(ValueError, match="one entry per result"):
        plotting.plot_importance_comparison([fitted["mdi"], fitted["perm"]], labels=["a"])


def test_comparison_needs_the_same_features():
    words = np.array(["cheap pills", "team meeting", "cheap watches", "meeting notes"] * 10)
    data = {"title": words.astype(object)}
    y = np.array([1, 0, 1, 0] * 10)
    model = bamboo_forest.RandomForestClassifier(n_estimators=5, text_features=["title"])
    model.fit(data, y)
    with pytest.raises(ValueError, match="same features"):
        plotting.plot_importance_comparison(
            [importance.mdi(model), importance.permutation(model, data, y)]
        )


def test_shap_summary(fitted):
    ax = plotting.plot_shap_summary(fitted["shap"], figsize=(7, 4), top=3)
    _check(ax, (7, 4))
    assert ax.get_xlabel() == "SHAP value (contribution to the prediction)"
    assert len(ax.get_yticklabels()) == 3
    colorbar_axes = [a for a in ax.figure.axes if a is not ax]
    assert len(colorbar_axes) == 1
    assert colorbar_axes[0].get_ylabel() == "feature value (grey: missing; dark grey: categorical)"
    # A categorical feature has no colour scale: one grey for all its points.
    ax = plotting.plot_shap_summary(fitted["shap"])
    row = [str(t.get_text()) for t in ax.get_yticklabels()].index("region")
    colors = set()
    for coll in ax.collections:
        coll_any: Any = coll
        offsets = np.asarray(coll_any.get_offsets(), dtype=float)
        if len(offsets) and np.allclose(np.round(offsets[:, 1]), row):
            colors |= {tuple(c) for c in np.round(np.asarray(coll_any.get_facecolors()), 3)}
    expected = np.round(np.asarray(matplotlib.colors.to_rgba(plotting.CATEGORICAL, 0.6)), 3)
    assert colors == {tuple(expected)}


def test_shap_dependence_and_categories(fitted):
    ex = fitted["shap"]
    ax = plotting.plot_shap_dependence(ex, "income")
    _check(ax)
    assert ax.get_xlabel() == "income"
    assert "SHAP value of income" in ax.get_ylabel()
    # Coloured by the strongest interaction, here the categorical region.
    legend: Any = ax.get_legend()
    assert legend.get_title().get_text() == "region"
    plt.close("all")
    ax = plotting.plot_shap_dependence(ex, "income", color_by="age")
    assert len(ax.figure.axes) == 2  # a numerical feature: a colour bar
    plt.close("all")
    plt.close("all")
    ax = plotting.plot_shap_dependence(ex, "region", color_by=None, figsize=(4, 3))
    _check(ax, (4, 3))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["east", "north", "south"]
    assert len(ax.figure.axes) == 1
    with pytest.raises(ValueError, match="unknown feature"):
        plotting.plot_shap_dependence(ex, "height")
    # Coloured by a categorical feature: one colour per category, in a legend.
    ax = plotting.plot_shap_dependence(ex, "income", color_by="region")
    _check(ax)
    legend: Any = ax.get_legend()
    assert legend.get_title().get_text() == "region"
    assert [t.get_text() for t in legend.get_texts()] == ["east", "north", "south"]
    assert len(ax.figure.axes) == 1  # no colour bar


def test_dependence_refuses_too_many_categories():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.random(200), "c": rng.choice([f"k{i}" for i in range(12)], 200)})
    model = bamboo_forest.BoostRegressor(n_estimators=5).fit(df, df["x"])
    ex = importance.shap(model, df)
    with pytest.raises(ValueError, match="12 categories"):
        plotting.plot_shap_dependence(ex, "x", color_by="c")


def test_waterfall_prints_integers_without_exponent():
    df = pd.DataFrame({"gain": [15024.0, 0.0] * 50, "share": [0.123456, 0.5] * 50})
    model = bamboo_forest.BoostRegressor(n_estimators=5).fit(df, df["gain"])
    ax = plotting.plot_shap_waterfall(importance.shap(model, df), 0)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert "gain = 15024" in labels
    assert "share = 0.1235" in labels


def test_shap_waterfall_adds_up(fitted):
    ex = fitted["shap"]
    ax: Any = plotting.plot_shap_waterfall(ex, 5, top=2)
    _check(ax)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert len(labels) == 3
    assert labels[-1] == "2 other features"
    end = ex.base_values[5] + ex.values[5].sum()
    assert f"this row {end:.4g}" in ax.get_xlabel()
    np.testing.assert_allclose(sum(p.get_width() for p in ax.patches), ex.values[5].sum())
    with pytest.raises(IndexError):
        plotting.plot_shap_waterfall(ex, 500)


def test_shap_interactions(fitted):
    ax = plotting.plot_shap_interactions(fitted["shap"], figsize=(5, 4))
    _check(ax, (5, 4))
    image = np.asarray(ax.get_images()[0].get_array())
    np.testing.assert_allclose(image, image.T)
    plain = importance.shap(fitted["model"], fitted["df"].iloc[:10])
    with pytest.raises(ValueError, match="interactions=True"):
        plotting.plot_shap_interactions(plain)


def test_multiclass_charts_need_an_output():
    rng = np.random.default_rng(1)
    x = rng.random((200, 3))
    labels = np.array(["a", "b", "c"])[(x[:, 0] * 3).astype(int)]
    clf = bamboo_forest.RandomForestClassifier(n_estimators=10).fit(x, labels)
    ex = importance.shap(clf, x[:40])
    with pytest.raises(ValueError, match="output="):
        plotting.plot_shap_summary(ex)
    ax = plotting.plot_shap_summary(ex, output="b")
    assert "output b" in ax.get_title(loc="left")
    ax = plotting.plot_shap_waterfall(ex, 0, output="c")
    assert "probability" in ax.get_xlabel()
    ax = plotting.plot_importance(ex)
    assert "summed over outputs" in ax.get_xlabel()


@pytest.fixture(scope="module")
def effects(fitted) -> Any:
    df = fitted["df"].copy()
    df.loc[:30, "age"] = np.nan
    return inspection.partial_dependence(fitted["model"], df, fitted["y"], n_samples=200)


def test_plot_partial_dependence_numerical_with_missing_values(effects):
    ax = plotting.plot_partial_dependence(effects, "age", figsize=(6, 4.5))
    _check(ax, (6, 4.5))
    fig = ax.figure
    # Curves, histogram, missing-value panel and the spacer below it.
    assert len(fig.axes) == 4
    labels = ax.get_legend_handles_labels()[1]
    assert labels == [
        "ICE (100 rows)",
        "middle 80% of ICE curves",
        "partial dependence",
        "accumulated local effects",
        "mean prediction of rows near x",
        "mean target of rows near x",
    ]
    assert ax.get_ylabel() == "prediction"
    assert "range" in ax.get_title(loc="right")
    assert any(a.get_xlabel() == "age" for a in fig.axes)
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ["missing"]


def test_plot_partial_dependence_centered_and_categorical(effects):
    ax = plotting.plot_partial_dependence(effects, "income", centered=True, ice=False, ale=False)
    _check(ax)
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["middle 80% of ICE curves", "partial dependence"]
    assert ax.get_ylabel().startswith("change in prediction\nfrom income = ")
    assert len(ax.figure.axes) == 2  # no missing values: no side panel
    ax = plotting.plot_partial_dependence(effects, "region", title="Region")
    _check(ax)
    assert ax.get_title(loc="left") == "Region"
    hist = ax.figure.axes[1]
    assert [t.get_text() for t in hist.get_xticklabels()] == ["east", "north", "south"]
    assert hist.get_xlabel() == "region (category)"


def test_plot_partial_dependence_draws_every_class():
    rng = np.random.default_rng(5)
    X = rng.random((300, 2))
    labels = np.array(["a", "b", "c"])[np.digitize(X[:, 0], [0.3, 0.6])]
    model = bamboo_forest.RandomForestClassifier(n_estimators=10).fit(X, labels)
    r = inspection.partial_dependence(model, X)
    ax = plotting.plot_partial_dependence(r, "f0")
    _check(ax)
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "class"
    assert [t.get_text() for t in legend.get_texts()] == ["a", "b", "c"]
    one = plotting.plot_partial_dependence(r, "f0", output="b")
    assert one.get_ylabel() == "probability of b"
    # More classes than colours: the most likely ones by default, or one.
    many = np.array([str(i) for i in range(10)])[np.minimum(rng.integers(0, 12, 300), 9)]
    wide = inspection.partial_dependence(
        bamboo_forest.RandomForestClassifier(n_estimators=5).fit(X, many), X
    )
    ax = plotting.plot_partial_dependence(wide, "f0")
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "class (8 most likely of 10)"
    shown = [t.get_text() for t in legend.get_texts()]
    assert "9" in shown  # the class drawn three times as often
    assert len(shown) == 8
    with pytest.raises(ValueError, match="too many"):
        plotting.plot_partial_dependence(wide, "f0", output="all")
    assert plotting.plot_partial_dependence(wide, "f0", output="3").get_ylabel() == (
        "probability of 3"
    )


def test_plot_partial_dependence_grid(effects):
    axes = plotting.plot_partial_dependence_grid(effects, top=3, ncols=2, figsize=(9, 7))
    assert axes.shape == (3,)
    fig = axes[0].figure
    assert isinstance(fig.get_layout_engine(), TightLayoutEngine)
    np.testing.assert_allclose(fig.get_size_inches(), (9, 7))
    # Panels ordered by importance, sharing their vertical range.
    order = effects.importance().order()[:3]
    assert [a.get_title(loc="left") for a in axes] == [effects.feature_names[i] for i in order]
    assert len({a.get_ylim() for a in axes}) == 1
    assert len(fig.legends) == 1
    assert fig.get_suptitle().startswith("Feature effects")
    fig.canvas.draw()
    shown = plotting.plot_partial_dependence_grid(effects, top=2)[0].figure.get_suptitle()
    assert "the 2 features with the most varying partial dependence of 4" in shown
    chosen = plotting.plot_partial_dependence_grid(effects, ["region", "age"], sharey=False)
    assert [a.get_title(loc="left") for a in chosen] == ["region", "age"]
    with pytest.raises(TypeError):
        plotting.plot_partial_dependence_grid(effects["age"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ncols"):
        plotting.plot_partial_dependence_grid(effects, ncols=0)


def test_many_long_categories_fit_and_the_grid_legend_covers_every_panel():
    rng = np.random.default_rng(6)
    n = 2000
    names = [f"district-number-{i}" for i in range(40)]
    df = pd.DataFrame({"district": pd.Categorical(rng.choice(names, n)), "x": rng.random(n)})
    y = df["district"].cat.codes.to_numpy() % 7 + 3 * df["x"].to_numpy()
    model = bamboo_forest.BoostRegressor(n_estimators=30).fit(df, y)
    r = inspection.partial_dependence(model, df, n_samples=500)
    assert len(r["district"].grid) == 30  # the most frequent categories
    axes = plotting.plot_partial_dependence_grid(r, ncols=2, figsize=(10, 4.5))
    fig = axes[0].figure
    fig.canvas.draw()
    assert axes[0].get_title(loc="left") == "district"
    hist = next(a for a in fig.axes if a.get_xlabel() == "district (category)")
    labels = [t.get_text() for t in hist.get_xticklabels()]
    assert 5 < len(labels) < 30  # thinned to fit the panel
    assert all(len(s) <= 14 for s in labels)
    assert labels[0].startswith("distri…")
    # The categorical panel comes first; the legend still explains the curves.
    legend = {t.get_text() for t in fig.legends[0].get_texts()}
    assert {"partial dependence", "ICE (50 rows)", "accumulated local effects"} <= legend


def test_a_column_with_one_value_is_drawn_as_points():
    rng = np.random.default_rng(4)
    X = np.column_stack([np.full(200, 2.0), rng.random(200)])
    model = bamboo_forest.BoostRegressor(n_estimators=10).fit(X, X[:, 1])
    r = inspection.partial_dependence(model, X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = plotting.plot_partial_dependence(r, "f0")
    assert any(line.get_marker() == "D" for line in ax.get_lines())
    plt.close("all")


@pytest.fixture(scope="module")
def stopped():
    rng = np.random.default_rng(5)
    X = rng.random((1200, 4))
    y = (X[:, 0] + 0.5 * rng.random(1200) > 0.8).astype(int)
    return bamboo_forest.BoostClassifier(
        n_estimators=500, learning_rate=0.3, early_stopping_rounds=20, eval_metric="auc"
    ).fit(X[:800], y[:800], eval_set=(X[800:], y[800:]))


def test_training_history_with_an_eval_metric_has_two_panels(stopped):
    axes = plotting.plot_training_history(stopped, figsize=(9, 3.5))
    assert len(axes) == 2
    loss, metric = axes
    assert loss.get_ylabel() == "log_loss (lower is better)"
    assert metric.get_ylabel() == "auc (higher is better)"
    best = stopped.best_iteration_ + 1
    labels = loss.get_legend_handles_labels()[1]
    assert labels[:2] == ["training", "validation"]
    assert f"best iteration ({best} trees kept)" in labels
    assert "rounds after the best" in labels
    fig = loss.figure
    assert fig.get_size_inches().tolist() == [9, 3.5]
    assert isinstance(fig.get_layout_engine(), TightLayoutEngine)
    assert "best iteration" in fig.get_suptitle()
    plt.close("all")


def test_training_history_of_the_loss_alone_and_checks(stopped):
    rng = np.random.default_rng(6)
    X = rng.random((300, 2))
    model = bamboo_forest.BoostRegressor(n_estimators=15).fit(X, X[:, 0])
    (ax,) = plotting.plot_training_history(model.training_history_)
    assert ax.get_ylabel() == "rmse (lower is better)"
    assert ax.get_legend_handles_labels()[1] == ["training"]
    assert "15 iterations" in ax.get_title(loc="left")
    _, given = plt.subplots()
    with pytest.raises(ValueError, match="2 axes"):
        plotting.plot_training_history(stopped, ax=given)
    _, pair = plt.subplots(1, 2)
    assert len(plotting.plot_training_history(stopped, ax=list(pair))) == 2
    old = bamboo_forest.TrainingHistory(
        loss=None,
        loss_higher_is_better=False,
        train_loss=np.array([]),
        validation_loss=None,
        metrics=(),
        metrics_higher_is_better=(),
        validation_metrics={},
        best_iteration=None,
    )
    with pytest.raises(ValueError, match=r"0\.4 or earlier"):
        plotting.plot_training_history(old)
    plt.close("all")


def test_training_history_draws_a_panel_per_eval_metric():
    rng = np.random.default_rng(7)
    X = rng.random((900, 3))
    y = (X[:, 0] + 0.5 * rng.random(900) > 0.8).astype(int)
    model = bamboo_forest.BoostClassifier(
        n_estimators=300,
        learning_rate=0.3,
        early_stopping_rounds=15,
        eval_metric=["log_loss", "auc", "accuracy"],
    ).fit(X[:600], y[:600], eval_set=(X[600:], y[600:]))
    axes = plotting.plot_training_history(model)
    assert len(axes) == 3
    titles = [a.get_title(loc="left") for a in axes]
    assert titles == ["Loss (chooses the best iteration)", "Eval metric", "Eval metric"]
    assert [a.get_ylabel() for a in axes[1:]] == [
        "auc (higher is better)",
        "accuracy (higher is better)",
    ]
    # The best iteration is marked on every panel, the point on the loss only.
    assert model.best_iteration_ is not None
    best = model.best_iteration_ + 1
    for a in axes:
        assert f"best iteration ({best} trees kept)" in a.get_legend_handles_labels()[1]
    assert len(axes[0].lines) == 4  # training, validation, best line, best point
    assert len(axes[1].lines) == 2  # validation, best line
    plt.close("all")
