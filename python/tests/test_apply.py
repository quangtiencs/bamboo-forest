"""Leaf indices (``apply``) of forests, boosters and probabilistic regression."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 4))
    return x, x[:, 0] * x[:, 1] + np.sin(3 * x[:, 2])


@pytest.mark.parametrize(
    "est",
    [
        bamboo.RandomForestRegressor(n_estimators=10),
        bamboo.BoostRegressor(n_estimators=40),
        bamboo.BoostRegressor(n_estimators=40, growth="leafwise"),
        bamboo.ProbabilisticRegressor(n_estimators=40),
    ],
    ids=repr,
)
def test_apply_identifies_leaves(est):
    x, y = _data()
    est.fit(x, y)
    leaves = est.apply(x)
    assert leaves.shape == (len(x), est.n_trees_ if hasattr(est, "n_trees_") else 10)
    assert leaves.dtype == np.int64
    assert leaves.min() >= 0
    # Rows sharing a leaf in every tree get the same prediction.
    _, first, inverse = np.unique(leaves, axis=0, return_index=True, return_inverse=True)
    pred = est.predict(x)
    np.testing.assert_array_equal(pred, pred[first][inverse.ravel()])


def test_boosted_leaf_embedding_feeds_a_linear_model():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import OneHotEncoder

    x, y = _data()
    gb = bamboo.BoostRegressor(n_estimators=50).fit(x[:2000], y[:2000])
    enc = OneHotEncoder(handle_unknown="ignore").fit(gb.apply(x[:2000]))
    lin = Ridge(alpha=1.0).fit(enc.transform(gb.apply(x[:2000])), y[:2000])
    score = lin.score(enc.transform(gb.apply(x[2000:])), y[2000:])
    assert score > 0.8


def test_classifier_with_categorical_target_statistics():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 40, size=2000)  # above 16 categories: target statistics
    y = (codes % 3 == 0).astype(int)
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"c": pd.Categorical(codes), "x": rng.normal(size=2000)})
    clf = bamboo.BoostClassifier(n_estimators=20).fit(df, y)
    assert clf.apply(df).shape == (2000, clf.n_trees_)
