"""SHAP values: additivity against raw predictions, sanity on known structure."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 4))
    x[::11, 2] = np.nan
    y = 2.0 * x[:, 0] + np.where(np.isnan(x[:, 2]), 0.0, x[:, 2]) + 0.1 * rng.normal(size=600)
    return x, y


@pytest.mark.parametrize("growth", ["depthwise", "leafwise", "oblivious"])
def test_boost_regressor_shap_adds_up_to_raw_score(data, growth):
    x, y = data
    m = bamboo.BoostRegressor(n_estimators=50, growth=growth).fit(x, y)
    phi = m.shap_values(x)
    assert phi.shape == (600, 5)
    np.testing.assert_allclose(phi.sum(axis=1), m.predict(x), atol=1e-9)
    # The irrelevant feature gets (almost) nothing, the strong one the most.
    mean_abs = np.abs(phi[:, :4]).mean(axis=0)
    assert int(np.argmax(mean_abs)) == 0
    assert mean_abs[1] < 0.05 * mean_abs[0]
    # The expected value is shared by all rows.
    assert np.ptp(phi[:, -1]) == 0.0


def test_boost_classifier_shap_explains_the_logit(data):
    x, y = data
    yc = (y > 0).astype(int)
    m = bamboo.BoostClassifier(n_estimators=30).fit(x, yc)
    phi = m.shap_values(x)
    assert phi.shape == (600, 5)
    np.testing.assert_allclose(phi.sum(axis=1), m.decision_function(x), atol=1e-9)
    y3 = np.digitize(y, [-1.0, 1.0])
    m3 = bamboo.BoostClassifier(n_estimators=20).fit(x, y3)
    phi3 = m3.shap_values(x)
    assert phi3.shape == (600, 5, 3)
    np.testing.assert_allclose(phi3.sum(axis=1), m3.decision_function(x), atol=1e-9)


def test_forest_shap_adds_up_to_prediction(data):
    x, y = data
    reg = bamboo.RandomForestRegressor(n_estimators=20).fit(x, y)
    np.testing.assert_allclose(reg.shap_values(x).sum(axis=1), reg.predict(x), atol=1e-9)
    clf = bamboo.RandomForestClassifier(n_estimators=20).fit(x, y > 0)
    phi = clf.shap_values(x)
    assert phi.shape == (600, 5, 2)
    np.testing.assert_allclose(phi.sum(axis=1), clf.predict_proba(x), atol=1e-9)


def test_categorical_target_statistics_credit_the_source_feature():
    rng = np.random.default_rng(1)
    n = 3000
    city = rng.integers(0, 200, n)
    effect = rng.normal(size=200)
    x = np.column_stack([rng.normal(size=n), city]).astype(float)
    y = x[:, 0] + effect[city] + 0.1 * rng.normal(size=n)
    m = bamboo.BoostRegressor(
        n_estimators=100, categorical_features=[1], cat_encoding="target"
    ).fit(x, y)
    phi = m.shap_values(x)
    assert phi.shape == (n, 3)
    np.testing.assert_allclose(phi.sum(axis=1), m.predict(x), atol=1e-9)
    assert np.abs(phi[:, 1]).mean() > 0.3


def test_probabilistic_regressor_shap_explains_raw_parameters(data):
    x, y = data
    m = bamboo.ProbabilisticRegressor(distribution="normal", n_estimators=50).fit(x, y)
    phi = m.shap_values(x)
    assert phi.shape == (600, 5, 2)
    # The location parameter is the mean of a normal distribution.
    np.testing.assert_allclose(phi[:, :, 0].sum(axis=1), m.predict(x), atol=1e-9)


def test_models_without_shap_values():
    assert not hasattr(bamboo.IsolationForest(), "shap_values")
    assert not hasattr(bamboo.DensityForest(), "shap_values")
