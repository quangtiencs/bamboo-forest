"""SHAP values: additivity against raw predictions, sanity on known structure."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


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
    m = bamboo_forest.BoostRegressor(n_estimators=50, growth=growth).fit(x, y)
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
    m = bamboo_forest.BoostClassifier(n_estimators=30).fit(x, yc)
    phi = m.shap_values(x)
    assert phi.shape == (600, 5)
    np.testing.assert_allclose(phi.sum(axis=1), m.decision_function(x), atol=1e-9)
    y3 = np.digitize(y, [-1.0, 1.0])
    m3 = bamboo_forest.BoostClassifier(n_estimators=20).fit(x, y3)
    phi3 = m3.shap_values(x)
    assert phi3.shape == (600, 5, 3)
    np.testing.assert_allclose(phi3.sum(axis=1), m3.decision_function(x), atol=1e-9)


def test_forest_shap_adds_up_to_prediction(data):
    x, y = data
    reg = bamboo_forest.RandomForestRegressor(n_estimators=20).fit(x, y)
    np.testing.assert_allclose(reg.shap_values(x).sum(axis=1), reg.predict(x), atol=1e-9)
    clf = bamboo_forest.RandomForestClassifier(n_estimators=20).fit(x, y > 0)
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
    m = bamboo_forest.BoostRegressor(
        n_estimators=100, categorical_features=[1], cat_encoding="target"
    ).fit(x, y)
    phi = m.shap_values(x)
    assert phi.shape == (n, 3)
    np.testing.assert_allclose(phi.sum(axis=1), m.predict(x), atol=1e-9)
    assert np.abs(phi[:, 1]).mean() > 0.3


def test_probabilistic_regressor_shap_explains_raw_parameters(data):
    x, y = data
    m = bamboo_forest.ProbabilisticRegressor(distribution="normal", n_estimators=50).fit(x, y)
    phi = m.shap_values(x)
    assert phi.shape == (600, 5, 2)
    # The location parameter is the mean of a normal distribution.
    np.testing.assert_allclose(phi[:, :, 0].sum(axis=1), m.predict(x), atol=1e-9)


def test_models_without_shap_values():
    assert not hasattr(bamboo_forest.IsolationForest(), "shap_values")
    assert not hasattr(bamboo_forest.DensityForest(), "shap_values")


@pytest.mark.parametrize(
    "est",
    [
        bamboo_forest.BoostRegressor(n_estimators=30),
        bamboo_forest.RandomForestRegressor(n_estimators=5, max_depth=6),
        bamboo_forest.BoostClassifier(n_estimators=10),
        bamboo_forest.ProbabilisticRegressor(n_estimators=10),
    ],
    ids=repr,
)
def test_interaction_values_add_up(est):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = x[:, 0] * x[:, 1] + x[:, 2]
    if isinstance(est, bamboo_forest.BoostClassifier):
        y = (y > 0).astype(int)
    est.fit(x, y)
    inter = est.shap_interaction_values(x[:20])
    shap = est.shap_values(x[:20])
    if inter.ndim == 3:
        assert inter.shape == (20, 4, 4)
        np.testing.assert_allclose(inter[:, :3, :3].sum(axis=2), shap[:, :3], atol=1e-9)
        np.testing.assert_allclose(inter, inter.transpose(0, 2, 1), atol=1e-9)
        np.testing.assert_allclose(inter[:, 3, 3], shap[:, 3], atol=1e-9)
    else:
        assert inter.shape == (20, 4, 4, 2)
        np.testing.assert_allclose(inter[:, :3, :3].sum(axis=2), shap[:, :3], atol=1e-9)


def test_interactions_find_the_product_term():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 3))
    y = x[:, 0] * x[:, 1] + x[:, 2]
    m = bamboo_forest.BoostRegressor(n_estimators=200).fit(x, y)
    strength = np.abs(m.shap_interaction_values(x[:200])).mean(axis=0)
    assert strength[0, 1] > 5 * max(strength[0, 2], strength[1, 2])


def test_interactions_with_target_statistics_columns():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 40, size=1500)  # target statistics, one column per class
    x = rng.normal(size=1500)
    y = (codes % 3 + (x > 0)) % 3
    df = pd.DataFrame({"c": pd.Categorical(codes), "x": x})
    clf = bamboo_forest.BoostClassifier(n_estimators=20).fit(df, y)
    inter = clf.shap_interaction_values(df[:30])
    shap = clf.shap_values(df[:30])
    assert inter.shape == (30, 3, 3, 3)
    np.testing.assert_allclose(inter[:, :2, :2].sum(axis=2), shap[:, :2], atol=1e-9)
    np.testing.assert_allclose(inter, inter.transpose(0, 2, 1, 3), atol=1e-9)


@pytest.mark.parametrize(
    ("est", "raw"),
    [
        (bamboo_forest.BoostRegressor(n_estimators=40), "predict"),
        (bamboo_forest.BoostClassifier(n_estimators=20), "decision_function"),
        (bamboo_forest.RandomForestClassifier(n_estimators=10, max_depth=8), "predict_proba"),
        (bamboo_forest.ProbabilisticRegressor(n_estimators=20), None),
    ],
    ids=lambda v: type(v).__name__ if not isinstance(v, str | None) else str(v),
)
def test_interventional_shap_adds_up(data, est, raw):
    x, y = data
    target = (y > 0).astype(int) if "Classifier" in type(est).__name__ else y
    est.fit(x, target)
    background = x[::20]
    phi = est.shap_values(x[:50], background=background)
    if raw is None:  # raw distribution parameters
        out, out_bg = est._predict_view(x[:50], "raw"), est._predict_view(background, "raw")
    else:
        out, out_bg = getattr(est, raw)(x[:50]), getattr(est, raw)(background)
    np.testing.assert_allclose(phi.sum(axis=1), out, atol=1e-9)
    np.testing.assert_allclose(phi[0, -1], np.mean(out_bg, axis=0), atol=1e-9)


def test_interventional_shap_of_an_additive_model_is_centred_shape_functions():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2000, 3))
    x[:, 1] = x[:, 0] + 0.3 * rng.normal(size=2000)  # strongly correlated features
    y = np.sin(x[:, 0]) + x[:, 1] ** 2 + 0.5 * x[:, 2] + 0.1 * rng.normal(size=2000)
    m = bamboo_forest.BoostRegressor(n_estimators=60, interaction_constraints=[[0], [1], [2]]).fit(
        x, y
    )
    bg, rows = x[:40], x[100:110]
    phi = m.shap_values(rows, background=bg)
    # f(x) = g0(x0) + g1(x1) + g2(x2): phi_i = g_i(x_i) - mean_z g_i(z_i), i.e.
    # the mean over z of f(x_i, z_rest) - f(z).
    for i in range(3):
        hybrid = np.repeat(bg[None, :, :], len(rows), axis=0)
        hybrid[:, :, i] = rows[:, i : i + 1]
        expected = m.predict(hybrid.reshape(-1, 3)).reshape(len(rows), -1).mean(axis=1)
        expected -= m.predict(bg).mean()
        np.testing.assert_allclose(phi[:, i], expected, atol=1e-9)


def test_interventional_shap_with_target_statistics_and_checks():
    rng = np.random.default_rng(1)
    n = 2000
    city = rng.integers(0, 100, n)
    x = np.column_stack([rng.normal(size=n), city]).astype(float)
    y = x[:, 0] + rng.normal(size=100)[city]
    m = bamboo_forest.BoostRegressor(
        n_estimators=50, categorical_features=[1], cat_encoding="target"
    ).fit(x, y)
    phi = m.shap_values(x[:30], background=x[-30:])
    assert phi.shape == (30, 3)
    np.testing.assert_allclose(phi.sum(axis=1), m.predict(x[:30]), atol=1e-9)
    with pytest.raises(ValueError, match="0 sample"):
        m.shap_values(x[:3], background=x[:0])
    with pytest.raises(ValueError, match="expecting 2 features"):
        m.shap_values(x[:3], background=x[:5, :1])
