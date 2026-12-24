import json
import pickle
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest as SkIF
from sklearn.ensemble import RandomTreesEmbedding as SkRTE
from sklearn.metrics import roc_auc_score

import bamboo_forest
from bamboo_forest import (
    DensityForest,
    IsolationForest,
    ProbabilisticRegressor,
    RandomTreesEmbedding,
)


def _auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def test_isolation_forest_matches_sklearn(rng):
    inliers = rng.normal(size=(1000, 4))
    outliers = rng.uniform(-6, 6, size=(50, 4))
    X = np.vstack([inliers, outliers])
    labels = np.r_[np.zeros(1000), np.ones(50)]
    ours = IsolationForest(random_state=0).fit(X)
    ref = SkIF(random_state=0).fit(X)
    auc_ours = _auc(-ours.score_samples(X), labels)
    auc_ref = _auc(-ref.score_samples(X), labels)
    assert auc_ours >= auc_ref - 0.02, (auc_ours, auc_ref)
    assert ours.offset_ == -0.5
    # Same scale as scikit-learn's scores.
    assert abs(np.median(ours.score_samples(X)) - np.median(ref.score_samples(X))) < 0.05
    c = IsolationForest(contamination=0.05).fit(X)
    assert abs(np.mean(c.predict(X) == -1) - 0.05) < 0.01


def test_random_trees_embedding(rng):
    X = rng.normal(size=(200, 3))
    emb = RandomTreesEmbedding(n_estimators=10, max_depth=3).fit(X)
    Z = emb.transform(X)
    assert Z.shape == (200, emb.n_output_features_)
    np.testing.assert_array_equal(Z.sum(axis=1), 10)
    assert emb.n_output_features_ <= 10 * 8
    ref = SkRTE(n_estimators=10, max_depth=3, random_state=0).fit(X)
    assert ref.transform(X).shape[1] <= 80


def test_linear_density_leaves(rng, tmp_path):
    # Correlated 5-D Gaussian: large leaves have gradients a constant misses.
    a = rng.normal(size=(5, 5))
    X, Xt = rng.normal(size=(5000, 5)) @ a / 2, rng.normal(size=(5000, 5)) @ a / 2
    const = DensityForest(n_estimators=50).fit(X)
    linear = DensityForest(n_estimators=50, leaf_model="linear").fit(X)
    assert linear.score(Xt) > const.score(Xt) + 0.05
    path = tmp_path / "density.bamboo_forest"
    linear.save(path)
    loaded = bamboo_forest.load(path)
    assert isinstance(loaded, DensityForest)
    np.testing.assert_array_equal(loaded.density(Xt[:50]), linear.density(Xt[:50]))
    with pytest.raises(ValueError, match="leaf_model"):
        DensityForest(leaf_model="cubic").fit(X)


def _single_tree(**kw: Any) -> DensityForest:
    """One density tree on all rows (DET, Ram & Gray 2011)."""
    return DensityForest(n_estimators=1, sample_fraction=1.0, max_leaf_size=10, **kw)


def test_density_tree_and_forest(rng):
    X = rng.normal(size=(3000, 2))
    tree = _single_tree().fit(X)
    forest = DensityForest(n_estimators=50).fit(X)
    probe = np.array([[0.0, 0.0], [2.5, 2.5], [50.0, 50.0]])
    true = np.exp(-0.5 * (probe**2).sum(axis=1)) / (2 * np.pi)
    d = forest.density(probe)
    assert abs(d[0] - true[0]) / true[0] < 0.25
    assert d[1] < d[0]
    # Far outside the data only the background Gaussian remains: tiny but positive,
    # so log-likelihoods stay finite; without it the density is exactly zero.
    assert 0.0 < d[2] < 1e-100
    assert np.isfinite(tree.score_samples(probe)[2])
    bare = _single_tree(tail_weight=0.0).fit(X)
    assert np.isneginf(bare.score_samples(probe)[2])
    # Held-out log-likelihood: the forest beats the single tree.
    Xt = rng.normal(size=(2000, 2))
    inside = np.all(np.abs(Xt) < 3, axis=1)
    assert forest.score(Xt[inside]) > tree.score(Xt[inside])


@pytest.mark.parametrize(
    ("dist", "make_y"),
    [
        ("normal", lambda rng, x: 2 * x + (0.1 + x) * rng.normal(size=x.shape)),
        ("lognormal", lambda rng, x: np.exp(x + 0.3 * rng.normal(size=x.shape))),
        ("gamma", lambda rng, x: rng.gamma(2.0, (1 + x) / 2.0)),
        ("poisson", lambda rng, x: rng.poisson(1 + 5 * x).astype(float)),
        (
            "negative_binomial",
            lambda rng, x: rng.negative_binomial(2, 2 / (2 + 1 + 5 * x)).astype(float),
        ),
        ("weibull", lambda rng, x: (1 + x) * rng.weibull(1.5, size=x.shape)),
        ("exponential", lambda rng, x: rng.exponential(1 + x)),
        ("laplace", lambda rng, x: x + rng.laplace(size=x.shape)),
        ("student_t", lambda rng, x: x + rng.standard_t(3, size=x.shape)),
        ("beta", lambda rng, x: rng.beta(1 + 4 * x, 2)),
        (
            "zero_inflated_poisson",
            lambda rng, x: (
                np.where(rng.uniform(size=x.shape) < 0.6 - 0.4 * x, 0, 1)
                * rng.poisson(1 + 4 * x).astype(float)
            ),
        ),
        (
            "zero_inflated_negative_binomial",
            lambda rng, x: (
                np.where(rng.uniform(size=x.shape) < 0.6 - 0.4 * x, 0, 1)
                * rng.negative_binomial(2, 2 / (2 + 1 + 4 * x)).astype(float)
            ),
        ),
        (
            "tweedie",
            lambda rng, x: np.where(
                (n := rng.poisson(2 * np.exp(-1 + 2 * x) ** 0.5)) > 0,
                rng.gamma(np.maximum(n, 1), 0.5 * np.exp(-1 + 2 * x) ** 0.5),
                0.0,
            ),
        ),
        (
            "hurdle_gamma",
            lambda rng, x: np.where(
                rng.uniform(size=x.shape) < 0.7 - 0.5 * x, 0.0, rng.gamma(2, 1 + 3 * x)
            ),
        ),
        (
            "hurdle_lognormal",
            lambda rng, x: np.where(
                rng.uniform(size=x.shape) < 0.3 + 0.5 * x,
                0.0,
                np.exp(x + 0.5 * rng.normal(size=x.shape)),
            ),
        ),
        ("logistic", lambda rng, x: 3 * x + rng.logistic(scale=0.2 + x)),
        ("loglogistic", lambda rng, x: np.exp(x + 0.3 * rng.logistic(size=x.shape))),
    ],
)
def test_probabilistic_regression_beats_marginal(dist, make_y, rng):
    x = rng.uniform(size=3000)
    y = make_y(rng, x)
    X = x[:, None]
    model = ProbabilisticRegressor(dist, n_estimators=200).fit(X[:2000], y[:2000])
    marginal = ProbabilisticRegressor(dist, n_estimators=1, learning_rate=1e-9).fit(
        X[:2000], y[:2000]
    )
    assert model.score(X[2000:], y[2000:]) > marginal.score(X[2000:], y[2000:])
    params = model.predict_params(X[:5])
    assert set(params) == set(model.param_names_)
    assert np.all(np.isfinite(model.predict(X[:5])))


def test_probreg_early_stopping_and_persistence(rng, tmp_path):
    x = rng.uniform(size=(1500, 1))
    y = x[:, 0] + rng.normal(size=1500)
    m = ProbabilisticRegressor(
        n_estimators=2000, learning_rate=0.2, early_stopping_rounds=20, validation_fraction=0.2
    )
    m.fit(x, y)
    assert m.best_iteration_ is not None
    path = tmp_path / "m.bamboo_forest"
    m.save(path)
    loaded = bamboo_forest.load(path)
    assert isinstance(loaded, ProbabilisticRegressor)
    np.testing.assert_array_equal(loaded.predict_variance(x), m.predict_variance(x))


def test_probreg_rejects_invalid_targets(rng):
    with pytest.raises(ValueError, match="must be > 0"):
        ProbabilisticRegressor("gamma").fit(rng.normal(size=(10, 1)), -np.ones(10))


def test_extended_isolation_forest_detects_off_axis_outliers() -> None:
    rng = np.random.default_rng(0)
    t = rng.normal(size=2000)
    X = np.column_stack([t, t + 0.1 * rng.normal(size=2000)])
    X = np.vstack([X, [[2.0, -2.0]]])  # inside both marginal ranges
    ranks = {}
    for method in ("standard", "extended", "generalized"):
        iso = IsolationForest(n_estimators=300, method=method).fit(X)
        s = iso.score_samples(X)
        ranks[method] = int((s[:-1] < s[-1]).sum())
    assert ranks["extended"] < 20  # top 1%
    assert ranks["extended"] < ranks["standard"]
    # Cuts inside the data never reach the empty corner directly: better than
    # axis-parallel cuts, weaker than the extended forest here.
    assert ranks["extended"] < ranks["generalized"] < ranks["standard"]
    with pytest.raises(ValueError, match="extension_level"):
        IsolationForest(method="extended", extension_level=2).fit(X)
    with pytest.raises(ValueError, match="extension_level requires"):
        IsolationForest(extension_level=1).fit(X)


def test_density_tree_cross_validated_pruning() -> None:
    rng = np.random.default_rng(0)
    train, test = rng.uniform(size=(3000, 3)), rng.uniform(size=(3000, 3))
    plain = _single_tree().fit(train).score_samples(test).mean()
    cv = _single_tree(cv_folds=5).fit(train).score_samples(test).mean()
    assert cv > plain + 0.05
    assert abs(cv) < 0.1  # the true log-density is 0
    with pytest.raises(ValueError, match="cv_folds"):
        _single_tree(cv_folds=1).fit(train)


def test_density_tree_files_load_as_one_tree_forests() -> None:
    # Files saved by the removed DensityTree carry its name and parameters.
    X = np.random.default_rng(1).normal(size=(500, 2))
    forest = _single_tree().fit(X)
    meta = json.loads(forest._metadata())
    meta["estimator"] = "DensityTree"
    for k in ("n_estimators", "max_features", "sample_fraction"):
        del meta["params"][k]
    old = forest._model.to_bytes(json.dumps(meta))
    loaded = bamboo_forest.DensityForest.from_bytes(old)
    assert isinstance(loaded, DensityForest)
    assert loaded.get_params() == forest.get_params()
    np.testing.assert_array_equal(loaded.density(X), forest.density(X))
    assert not hasattr(bamboo_forest, "DensityTree")


def test_isolation_forest_sample_weight_acts_like_repeated_rows() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2))
    w = np.where(np.arange(600) % 2 == 0, 3.0, 0.0)
    probe = np.array([[0.0, 0.0], [2.5, -2.5], [1.0, 0.5]])
    a = IsolationForest(n_estimators=400).fit(X, sample_weight=w).score_samples(probe)
    b = IsolationForest(n_estimators=400).fit(np.repeat(X[::2], 3, axis=0)).score_samples(probe)
    np.testing.assert_allclose(a, b, atol=0.02)
    with pytest.raises(ValueError, match="sample_weight"):
        IsolationForest().fit(X, sample_weight=-np.ones(600))


def test_sciforest_detects_clustered_anomalies():
    rng = np.random.default_rng(0)
    inliers = rng.normal(size=(1850, 2))
    cluster = 2.5 + 0.05 * rng.normal(size=(150, 2))
    X = np.vstack([inliers, cluster])
    is_anomaly = np.arange(len(X)) >= 1850

    def auc(method: str, **kw: Any) -> float:
        s = IsolationForest(method=method, **kw).fit(X).score_samples(X)
        return float(roc_auc_score(is_anomaly, -s))

    sci = auc("sciforest")
    assert sci > 0.97
    assert sci > auc("standard") + 0.05
    assert auc("sciforest", n_hyperplanes=1, extension_level=0) < sci
    m = IsolationForest(method="sciforest", contamination=0.075).fit(X)
    assert np.mean(m.predict(X)[is_anomaly] == -1) > 0.7
    again = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(again.score_samples(X), m.score_samples(X))
    with pytest.raises(ValueError, match="n_hyperplanes"):
        IsolationForest(n_hyperplanes=5).fit(X)


def test_density_far_from_the_data_keeps_a_finite_log_density():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1000, 2))
    m = bamboo_forest.DensityForest(n_estimators=10).fit(X)
    far = np.array([[200.0, -300.0], [0.0, 0.0]])
    log = m.score_samples(far)
    assert np.isfinite(log).all()
    assert log[0] < -5000
    assert m.density(far)[0] == 0.0  # the density itself underflows
    np.testing.assert_allclose(np.exp(log[1]), m.density(far)[1], rtol=1e-12)
    bare = bamboo_forest.DensityForest(n_estimators=10, tail_weight=0.0).fit(X)
    assert bare.score_samples(far)[0] == -np.inf
