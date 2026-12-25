"""bamboo_forest.inspection: partial dependence, ICE, ALE and conditional means."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import bamboo_forest
from bamboo_forest import inspection


@pytest.fixture(scope="module")
def additive():
    # y = 3 a + b², c is noise; a and b are independent.
    rng = np.random.default_rng(0)
    X = rng.random((1500, 3))
    y = 3 * X[:, 0] + X[:, 1] ** 2
    model = bamboo_forest.BoostRegressor(n_estimators=200).fit(X, y)
    return X, y, model


def test_effects_recover_an_additive_function(additive):
    X, y, model = additive
    pd_ = inspection.partial_dependence(model, X, y, n_samples=600)
    assert pd_.feature_names == ["f0", "f1", "f2"]
    assert pd_.metadata["n_samples"] == 600
    assert pd_.metadata["has_target"]
    assert pd_.rows.shape == (600,)
    assert np.all(np.diff(pd_.rows) > 0)
    np.testing.assert_allclose(pd_.predictions[:, 0], model.predict(X[pd_.rows]))
    a, b, c = pd_
    assert a.kind == "numerical"
    g = len(a.grid)
    assert a.ice.shape == (100, g, 1)
    assert pd_.ice_rows.shape == (100,)
    assert np.all(np.diff(pd_.ice_rows) > 0)
    assert pd_.metadata["n_ice"] == 100
    assert a.quantiles.shape == a.centered_quantiles.shape == (7, g, 1)
    lo, hi = a.band()
    assert np.all(lo <= a.average[:, 0])
    assert np.all(a.average[:, 0] <= hi)
    np.testing.assert_allclose(a.band(0.5)[0], a.quantiles[2, :, 0])
    with pytest.raises(ValueError, match=r"coverage=0\.7"):
        a.band(0.7)
    # Grids span the 2.5%-97.5% quantiles.
    assert a.grid[0] == pytest.approx(np.quantile(X[:, 0], 0.025), abs=1e-12)
    for e, rise in [(a, 3 * (a.grid[-1] - a.grid[0])), (b, b.grid[-1] ** 2 - b.grid[0] ** 2)]:
        assert e.average[-1, 0] - e.average[0, 0] == pytest.approx(rise, abs=0.2)
        assert e.ale is not None
        assert e.ale[-1, 0] - e.ale[0, 0] == pytest.approx(rise, abs=0.2)
    assert c.effect_range() < 0.15
    # An additive model gives parallel ICE curves.
    assert a.heterogeneity() < 0.05
    assert pd_.importance().order().tolist() == [0, 1, 2]
    # Conditional means follow the target; each row counts once.
    assert a.counts.sum() == 600
    assert a.mean_target is not None
    full = a.counts >= 5
    np.testing.assert_allclose(a.mean_prediction[full, 0], a.mean_target[full, 0], atol=0.25)
    assert a.missing_count == 0
    assert np.isnan(a.missing_prediction[0])
    assert a.missing.shape == (100, 1)
    # The kept curves are rows of the sample: recompute one.
    row = X[pd_.rows[pd_.ice_rows[3]]].copy()
    grid_rows = np.repeat(row[None], g, axis=0)
    grid_rows[:, 0] = a.grid
    np.testing.assert_allclose(a.ice[3, :, 0], model.predict(grid_rows), rtol=1e-12)


def test_summaries_use_every_row_and_match_the_full_curves(additive):
    X, _, model = additive
    full = inspection.partial_dependence(model, X, features=["f1"], n_samples=400, n_ice=400)
    some = inspection.partial_dependence(model, X, features=["f1"], n_samples=400, n_ice=20)
    f, s = full["f1"], some["f1"]
    curves = f.ice[:, :, 0]
    np.testing.assert_allclose(f.average[:, 0], curves.mean(axis=0), rtol=1e-12)
    levels = f.quantile_levels
    np.testing.assert_allclose(f.quantiles[:, :, 0], np.quantile(curves, levels, axis=0))
    centred = curves - curves[:, :1]
    np.testing.assert_allclose(f.centered_quantiles[:, :, 0], np.quantile(centred, levels, axis=0))
    shifted = curves - curves.mean(axis=1, keepdims=True)
    assert f.heterogeneity() == pytest.approx(shifted.std(axis=0).mean(), rel=1e-12)
    np.testing.assert_allclose(f.missing_average, f.missing.mean(axis=0), rtol=1e-12)
    centred_missing = f.missing[:, 0] - curves[:, 0]
    assert f.missing_band(0.9, centered=True) == pytest.approx(
        tuple(np.quantile(centred_missing, [0.05, 0.95]))
    )
    # Fewer curves kept: the same summaries, the kept curves a subset.
    np.testing.assert_array_equal(s.average, f.average)
    np.testing.assert_array_equal(s.quantiles, f.quantiles)
    assert s.heterogeneity() == f.heterogeneity()
    np.testing.assert_array_equal(s.ice, f.ice[some.ice_rows])
    none = inspection.partial_dependence(model, X, features=["f1"], n_samples=400, n_ice=0)
    assert none["f1"].ice.shape == (0, len(f.grid), 1)
    assert len(none.ice_rows) == 0
    with pytest.raises(ValueError, match="n_ice"):
        inspection.partial_dependence(model, X, n_ice=-1)


def test_results_are_deterministic_and_independent_of_n_jobs(additive):
    X, _, model = additive
    runs = []
    for n_jobs in (1, 4):
        model.set_params(n_jobs=n_jobs)
        runs.append(inspection.partial_dependence(model, X, features=["f0"], n_samples=300))
    model.set_params(n_jobs=-1)
    np.testing.assert_array_equal(runs[0].rows, runs[1].rows)
    np.testing.assert_array_equal(runs[0]["f0"].ice, runs[1]["f0"].ice)
    np.testing.assert_array_equal(runs[0]["f0"].quantiles, runs[1]["f0"].quantiles)
    np.testing.assert_array_equal(runs[0]["f0"].ale, runs[1]["f0"].ale)
    other = inspection.partial_dependence(model, X, features=["f0"], n_samples=300, random_state=1)
    assert not np.array_equal(other.rows, runs[0].rows)
    every = inspection.partial_dependence(model, X[:50], features=[0], n_samples=None)
    assert every.metadata["n_samples"] == 50


def test_interactions_spread_the_ice_curves():
    rng = np.random.default_rng(1)
    X = rng.random((1500, 2))
    y = np.where(X[:, 1] > 0.5, X[:, 0], -X[:, 0])
    model = bamboo_forest.BoostRegressor(n_estimators=200).fit(X, y)
    e = inspection.partial_dependence(model, X, features=["f0"], n_samples=500)["f0"]
    # The two halves cancel in the mean but not row by row.
    assert e.effect_range() < 0.2
    assert e.heterogeneity() > 0.2


def test_binary_classifiers_categories_and_missing_values():
    rng = np.random.default_rng(2)
    n = 1200
    df = pd.DataFrame(
        {
            "city": rng.choice(["hanoi", "hue", "saigon"], n),
            "age": np.where(rng.random(n) < 0.1, np.nan, rng.random(n) * 60 + 20),
        }
    )
    y = np.where((df["city"] == "hue") | (rng.random(n) < 0.1), "yes", "no")
    for model in (
        bamboo_forest.BoostClassifier(n_estimators=50),
        bamboo_forest.RandomForestClassifier(n_estimators=30),
    ):
        model.fit(df, y)
        r = inspection.partial_dependence(model, df, y)
        city = r["city"]
        assert city.kind == "categorical"
        assert city.ale is None
        assert city.grid_labels() == ["hanoi", "hue", "saigon"]
        o = r.output_index()
        assert r.output_names is not None
        assert r.output_names[o] == "yes"
        assert r.metadata["output_label"] == "probability of yes"
        assert city.mean_target is not None
        assert city.mean_target[1, o] == 1.0
        assert city.average[1, o] > 0.8 > city.average[0, o]
        age = r["age"]
        assert age.missing_count == int(df["age"].isna().sum())
        assert age.missing_target is not None
        assert 0 <= age.missing_target[o] <= 1
        assert np.isfinite(age.missing).all()
        assert np.isfinite(age.missing_average).all()
    # Boosters give the positive class only; forests every class.
    assert r.predictions.shape[1] == 2
    assert r.output_index() == 1


def test_multiclass_raw_responses_and_other_models(additive):
    X, y, _ = additive
    labels = np.digitize(X[:, 0], [0.33, 0.66])
    forest = bamboo_forest.RandomForestClassifier(n_estimators=20).fit(X, labels)
    r = inspection.partial_dependence(forest, X, labels, features=["f0"], n_samples=300)
    assert r.predictions.shape[1] == 3
    assert r.output_names is not None
    assert r.output_names.tolist() == [0, 1, 2]
    assert r["f0"].mean_target is not None
    np.testing.assert_allclose(r["f0"].mean_target.sum(axis=1), 1.0)
    booster = bamboo_forest.BoostClassifier(n_estimators=20).fit(X, labels > 0)
    raw = inspection.partial_dependence(booster, X, features=["f0"], response="raw")
    assert raw.metadata["label"] == "log-odds"
    with pytest.raises(ValueError, match="response='predict'"):
        inspection.partial_dependence(booster, X, labels > 0, response="raw")
    iso = bamboo_forest.IsolationForest(n_estimators=20).fit(X)
    assert inspection.partial_dependence(iso, X).metadata["response"] == "score_samples"
    density = bamboo_forest.DensityForest(n_estimators=5).fit(X)
    assert inspection.partial_dependence(density, X).metadata["label"] == "log density"
    with pytest.raises(ValueError, match="response='predict'"):
        inspection.partial_dependence(iso, X, y)


def test_feature_selection_pipelines_and_input_checks():
    rng = np.random.default_rng(3)
    n = 300
    data = {
        "title": np.array(["cheap pills", "team meeting"] * (n // 2), dtype=object),
        "emb": rng.random((n, 2)),
        "lat": rng.random(n),
        "lng": rng.random(n),
    }
    y = (data["lat"] ** 2 + data["lng"] ** 2 < 0.5).astype(int)
    model = bamboo_forest.RandomForestClassifier(
        n_estimators=10,
        text_features=["title"],
        geo_features=[("lat", "lng")],
        geo_processing={
            "layers": [{"name": "o", "calcer": "distance", "geometries": ["POINT (0 0)"]}]
        },
    ).fit(data, y)
    r = inspection.partial_dependence(model, data, n_samples=100)
    # Vector dimensions, tokens and derived features are not varied by default.
    assert r.feature_names == ["lat", "lng"]
    assert inspection.partial_dependence(model, data, features="emb[1]").feature_names == ["emb[1]"]
    bad_features: list[tuple[Any, str]] = [
        ("emb", "several features"),
        ("title", "text"),
        ("nope", "unknown feature"),
        (["lat", "lat"], "repeated"),
        ([9], "out of range"),
    ]
    for features, match in bad_features:
        with pytest.raises(ValueError, match=match):
            inspection.partial_dependence(model, data, features=features)
    bad_options: list[tuple[dict[str, Any], str]] = [
        ({"grid_size": 1}, "grid_size"),
        ({"percentiles": (0.5, 0.4)}, "percentiles"),
        ({"n_samples": 0}, "n_samples"),
        ({"random_state": -1}, "random_state"),
    ]
    for kwargs, match in bad_options:
        with pytest.raises(ValueError, match=match):
            inspection.partial_dependence(model, data, **kwargs)
    with pytest.raises(TypeError):
        inspection.partial_dependence(object(), data)
    ranker = bamboo_forest.BoostRanker(n_estimators=5).fit(
        data["emb"], y, group=np.repeat(np.arange(30), 10)
    )
    with pytest.raises(ValueError, match="ranking"):
        inspection.partial_dependence(ranker, data["emb"], y)
    assert inspection.partial_dependence(ranker, data["emb"]).metadata["label"] == "ranking score"


def test_results_repr_and_lookup(additive):
    X, _, model = additive
    r = inspection.partial_dependence(model, X, n_samples=100)
    assert "3 features" in repr(r)
    assert "FeatureEffect('f0'" in repr(r)
    assert r[1] is r["f1"]
    assert len(r) == 3
    with pytest.raises(KeyError):
        r["nope"]
    with pytest.raises(ValueError, match="unknown output"):
        r.output_index("nope")
    imp = r.importance()
    assert imp.method == "partial_dependence"
    assert imp.importances.shape == (3, 1)
