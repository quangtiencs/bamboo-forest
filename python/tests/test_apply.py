"""Leaf indices (``apply``) of forests, boosters and probabilistic regression."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 4))
    return x, x[:, 0] * x[:, 1] + np.sin(3 * x[:, 2])


@pytest.mark.parametrize(
    "est",
    [
        bamboo_forest.RandomForestRegressor(n_estimators=10),
        bamboo_forest.BoostRegressor(n_estimators=40),
        bamboo_forest.BoostRegressor(n_estimators=40, growth="leafwise"),
        bamboo_forest.ProbabilisticRegressor(n_estimators=40),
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
    gb = bamboo_forest.BoostRegressor(n_estimators=50).fit(x[:2000], y[:2000])
    enc = OneHotEncoder(handle_unknown="ignore").fit(gb.apply(x[:2000]))
    lin = Ridge(alpha=1.0).fit(enc.transform(gb.apply(x[:2000])), y[:2000])
    score = lin.score(enc.transform(gb.apply(x[2000:])), y[2000:])
    assert score > 0.8
    # The built-in embedding: one block of columns per tree, one 1 per block.
    emb = gb.leaf_embedding(x)
    assert emb.dtype == np.float32
    assert emb.shape[1] == gb._summary["n_leaves"]
    # Same leaves <=> same embedding.
    leaves = gb.apply(x)
    assert len(np.unique(emb, axis=0)) == len(np.unique(leaves, axis=0))
    np.testing.assert_array_equal(
        np.sort(np.unique(leaves, axis=0, return_index=True)[1]),
        np.sort(np.unique(emb, axis=0, return_index=True)[1]),
    )
    np.testing.assert_array_equal(emb.sum(axis=1), gb.n_trees_)
    lin2 = Ridge(alpha=1.0).fit(emb[:2000], y[:2000])
    assert lin2.score(emb[2000:], y[2000:]) == pytest.approx(score, abs=0.02)
    sparse = pytest.importorskip("scipy.sparse")
    csr = gb.leaf_embedding(x[:50], sparse_output=True)
    assert sparse.issparse(csr)
    np.testing.assert_array_equal(csr.toarray(), emb[:50])


@pytest.mark.parametrize(
    "est",
    [
        bamboo_forest.RandomForestClassifier(n_estimators=30),
        bamboo_forest.BoostRegressor(n_estimators=20),
        bamboo_forest.ProbabilisticRegressor(n_estimators=20),
    ],
    ids=repr,
)
def test_proximity_is_the_shared_leaf_fraction(est):
    x, y = _data()
    est.fit(x[:500], y[:500] > 0 if "Classifier" in type(est).__name__ else y[:500])
    leaves_a, leaves_b = est.apply(x[:40]), est.apply(x[100:130])
    expected = (leaves_a[:, None, :] == leaves_b[None, :, :]).mean(axis=2)
    np.testing.assert_allclose(est.proximity(x[:40], x[100:130]), expected, atol=1e-12)
    square = est.proximity(x[:40])
    assert square.shape == (40, 40)
    np.testing.assert_allclose(np.diag(square), 1.0)
    np.testing.assert_allclose(square, square.T)


def test_forest_proximity_finds_the_class_structure():
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(-2, 1, size=(200, 5)), rng.normal(2, 1, size=(200, 5))])
    y = np.repeat([0, 1], 200)
    rf = bamboo_forest.RandomForestClassifier(n_estimators=100).fit(x, y)
    prox = rf.proximity(x)
    same = prox[y[:, None] == y[None, :]].mean()
    other = prox[y[:, None] != y[None, :]].mean()
    assert same > 5 * other


def test_classifier_with_categorical_target_statistics():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 40, size=2000)  # above 16 categories: target statistics
    y = (codes % 3 == 0).astype(int)
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"c": pd.Categorical(codes), "x": rng.normal(size=2000)})
    clf = bamboo_forest.BoostClassifier(n_estimators=20).fit(df, y)
    assert clf.apply(df).shape == (2000, clf.n_trees_)
