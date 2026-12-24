"""Sparse oblique splits: learning, spaces, persistence, determinism, limits."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest

import bamboo_forest

SPACES = ["bin", "raw", "standardized"]


@pytest.fixture
def diagonal() -> tuple[np.ndarray, np.ndarray]:
    """Two informative features on very different scales, label on their sum."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(size=3000), 1000 * rng.uniform(size=3000)])
    y = (X[:, 0] + X[:, 1] / 1000 > 1).astype(int)
    return X, y


def test_an_oblique_stump_learns_a_diagonal(diagonal):
    X, y = diagonal
    stump: dict[str, Any] = {
        "n_estimators": 1,
        "max_depth": 1,
        "bootstrap": False,
        "max_features": None,
    }
    axis = bamboo_forest.RandomForestClassifier(**stump).fit(X, y)
    assert axis.score(X, y) < 0.8
    for space in ["bin", "standardized"]:
        m = bamboo_forest.RandomForestClassifier(
            **stump,
            oblique=True,
            oblique_space=space,
            oblique_features=2.0,
            oblique_projections=8,
        ).fit(X, y)
        assert m.score(X, y) > 0.95, space


def test_sparse_parity_beats_axis_aligned_forests():
    rng = np.random.default_rng(1)

    def parity(n: int) -> tuple[np.ndarray, np.ndarray]:
        X = rng.uniform(-1, 1, (n, 10))
        return X, (X[:, :3] > 0).sum(1) % 2

    X, y = parity(3000)
    Xt, yt = parity(3000)
    axis = bamboo_forest.RandomForestClassifier(n_estimators=100).fit(X, y)
    oblique = bamboo_forest.RandomForestClassifier(
        n_estimators=100, oblique=True, oblique_projections=10
    ).fit(X, y)
    assert oblique.score(Xt, yt) > axis.score(Xt, yt) + 0.05


@pytest.mark.parametrize("space", SPACES)
@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: bamboo_forest.RandomForestClassifier(n_estimators=10, **kw),
        lambda **kw: bamboo_forest.RandomForestClassifier(
            n_estimators=10, growth="leafwise", max_leaf_nodes=16, **kw
        ),
        lambda **kw: bamboo_forest.BoostClassifier(n_estimators=10, **kw),
        lambda **kw: bamboo_forest.BoostClassifier(n_estimators=10, growth="depthwise", **kw),
    ],
)
def test_models_roundtrip_and_ignore_the_thread_count(diagonal, make, space):
    X, y = diagonal
    X = X.copy()
    X[::13, 0] = np.nan
    m1 = make(oblique=True, oblique_space=space, n_jobs=1).fit(X, y)
    m4 = make(oblique=True, oblique_space=space, n_jobs=4).fit(X, y)
    p = m1.predict_proba(X)
    np.testing.assert_array_equal(p, m4.predict_proba(X))
    np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(m1)).predict_proba(X))
    back: Any = bamboo_forest.BambooForestEstimator.from_bytes(m1.to_bytes())
    np.testing.assert_array_equal(p, back.predict_proba(X))


def test_regressors_and_mixed_frames(diagonal):
    X, y = diagonal
    frame = pd.DataFrame(
        {
            "a": X[:, 0],
            "b": X[:, 1],
            "c": pd.Categorical(np.where(y == 1, "yes", "no")),
        }
    )
    target = X[:, 0] + X[:, 1] / 1000
    for model in [
        bamboo_forest.RandomForestRegressor(n_estimators=10, oblique=True),
        bamboo_forest.BoostRegressor(n_estimators=20, oblique=True),
        bamboo_forest.ProbabilisticRegressor(n_estimators=20, oblique=True),
    ]:
        model.fit(frame, target)
        assert np.isfinite(model.predict(frame)).all()


def test_importances_share_an_oblique_gain(diagonal):
    X, y = diagonal
    m = bamboo_forest.RandomForestClassifier(
        n_estimators=1,
        max_depth=1,
        bootstrap=False,
        oblique=True,
        oblique_features=2.0,
        oblique_projections=8,
    ).fit(X, y)
    imp = m.feature_importances_
    np.testing.assert_allclose(imp, [0.5, 0.5])


def test_unavailable_features_raise(diagonal):
    X, y = diagonal
    m = bamboo_forest.BoostClassifier(n_estimators=5, oblique=True).fit(X, y)
    with pytest.raises(Exception, match="oblique"):
        m.shap_values(X[:5])
    with pytest.raises(Exception, match="oblique"):
        m.to_onnx()
    # Without oblique splits in its trees a model still explains itself.
    axis = bamboo_forest.BoostClassifier(n_estimators=5).fit(X, y)
    assert axis.shap_values(X[:5]).shape[0] == 5


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"oblique_space": "rank"}, "oblique_space"),
        ({"oblique_features": 0.0}, "oblique_features"),
        ({"oblique_projections": 0}, "oblique_projections"),
        ({"monotone_constraints": [1, 0]}, "monotone"),
        ({"interaction_constraints": [[0], [1]]}, "interaction"),
    ],
)
def test_invalid_settings_raise(diagonal, params, message):
    X, y = diagonal
    with pytest.raises(ValueError, match=message):
        bamboo_forest.BoostRegressor(n_estimators=2, oblique=True, **params).fit(X, y)


def test_oblique_settings_are_ignored_when_off(diagonal):
    X, y = diagonal
    a = bamboo_forest.RandomForestClassifier(n_estimators=5).fit(X, y)
    b = bamboo_forest.RandomForestClassifier(
        n_estimators=5, oblique_space="raw", oblique_projections=7
    ).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_oblique_embedding_is_deterministic_and_persists(diagonal):
    X, _ = diagonal
    X = X.copy()
    X[::13, 1] = np.nan
    emb = bamboo_forest.RandomTreesEmbedding(n_estimators=20, oblique=True, n_jobs=1).fit(X)
    leaves = emb.apply(X)
    again = bamboo_forest.RandomTreesEmbedding(n_estimators=20, oblique=True, n_jobs=4).fit(X)
    np.testing.assert_array_equal(leaves, again.apply(X))
    back: Any = bamboo_forest.BambooForestEstimator.from_bytes(emb.to_bytes())
    np.testing.assert_array_equal(leaves, back.apply(X))
    np.testing.assert_array_equal(leaves, pickle.loads(pickle.dumps(emb)).apply(X))
    axis = bamboo_forest.RandomTreesEmbedding(n_estimators=20).fit(X)
    assert not np.array_equal(leaves, axis.apply(X))
    with pytest.raises(ValueError, match="oblique_features"):
        bamboo_forest.RandomTreesEmbedding(oblique=True, oblique_features=1.0).fit(X)


def test_rotated_density_forest_fits_correlated_data():
    rng = np.random.default_rng(1)

    def sample(n: int) -> np.ndarray:
        a = rng.normal(size=n)
        return np.column_stack([a, 10 * (a + 0.3 * rng.normal(size=n))])

    train, test = sample(3000), sample(3000)
    axis = bamboo_forest.DensityForest(n_estimators=50).fit(train)
    rotated = bamboo_forest.DensityForest(n_estimators=50, rotation=True).fit(train)
    assert rotated.score(test) > axis.score(test) + 0.05
    back: Any = bamboo_forest.BambooForestEstimator.from_bytes(rotated.to_bytes())
    np.testing.assert_array_equal(rotated.score_samples(test), back.score_samples(test))
