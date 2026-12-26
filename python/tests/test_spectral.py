"""ForestSpectralEmbedding: the encoder of random forest autoencoders."""

import pickle

import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import (
    BoostClassifier,
    BoostRanker,
    DensityForest,
    ForestSpectralEmbedding,
    ProbabilisticRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    RandomTreesEmbedding,
)


def _blobs(rng, n=300):
    labels = np.arange(n) % 3
    centers = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
    return centers[labels] + rng.normal(size=(n, 3)), labels


def _dense_kernel(leaves: np.ndarray) -> np.ndarray:
    """k(i, j) = mean over trees of 1[same leaf] / rows in the leaf."""
    n, b = leaves.shape
    k = np.zeros((n, n))
    for t in range(b):
        col = leaves[:, t]
        same = col[:, None] == col[None, :]
        counts = np.bincount(col)[col]
        k += same / counts[:, None]
    return k / b


def test_matches_the_dense_diffusion_map(rng):
    X, _ = _blobs(rng, 150)
    source = RandomTreesEmbedding(n_estimators=30, max_depth=4)
    emb = ForestSpectralEmbedding(source, n_components=3, diffusion_time=0.5).fit(X)
    leaves = emb.estimator_.apply(X)
    vals, vecs = np.linalg.eigh(_dense_kernel(leaves))
    vals, vecs = vals[::-1], vecs[:, ::-1]
    assert vals[0] == pytest.approx(1.0)
    np.testing.assert_allclose(emb.eigenvalues_, vals[1:4], atol=1e-8)
    Z = emb.transform(X)
    expect = np.sqrt(150) * vecs[:, 1:4] * vals[1:4] ** 0.5
    # Eigenvectors are defined up to sign.
    np.testing.assert_allclose(np.abs(Z), np.abs(expect), atol=1e-6)
    np.testing.assert_allclose(Z, emb.fit_transform(X))


def test_separates_clusters_and_embeds_new_samples(rng):
    X, labels = _blobs(rng)
    emb = ForestSpectralEmbedding(n_components=2).fit(X)
    Z = emb.transform(X)
    assert Z.shape == (300, 2)
    means = np.array([Z[labels == c].mean(axis=0) for c in range(3)])

    def nearest(z):
        return np.argmin(((z[:, None, :] - means[None]) ** 2).sum(axis=2), axis=1)

    assert np.mean(nearest(Z) == labels) > 0.95
    # New samples land next to their cluster.
    Xn, ln = _blobs(np.random.default_rng(1), 60)
    assert np.mean(nearest(emb.transform(Xn)) == ln) > 0.9


@pytest.mark.parametrize(
    "estimator",
    [
        RandomForestClassifier(n_estimators=20),
        RandomForestRegressor(n_estimators=20, max_depth=6),
        BoostClassifier(n_estimators=20),
        ProbabilisticRegressor(n_estimators=20),
    ],
    ids=lambda e: type(e).__name__,
)
def test_supervised_sources_save_and_load(rng, estimator, tmp_path):
    X, labels = _blobs(rng)
    y = labels if isinstance(estimator, (RandomForestClassifier, BoostClassifier)) else X[:, 0]
    emb = ForestSpectralEmbedding(estimator, n_components=2).fit(X, y)
    assert not hasattr(estimator, "_model"), "the estimator passed must stay unfitted"
    assert emb.n_trees_ == emb.estimator_.n_trees_ == 20
    Z = emb.transform(X)
    assert np.isfinite(Z).all()
    path = tmp_path / "spectral.bamboo_forest"
    emb.save(path)
    back = bamboo_forest.load(path)
    assert isinstance(back, ForestSpectralEmbedding)
    assert type(back.estimator) is type(estimator)
    assert back.estimator.get_params() == estimator.get_params()
    np.testing.assert_array_equal(back.transform(X), Z)
    again = pickle.loads(pickle.dumps(emb))
    np.testing.assert_array_equal(again.transform(X), Z)


def test_ranker_source_takes_fit_params(rng):
    X = rng.normal(size=(200, 3))
    rel = np.clip(np.round(X[:, 0] + 1), 0, 3)
    group = np.arange(200) // 10
    emb = ForestSpectralEmbedding(BoostRanker(n_estimators=10), n_components=2)
    assert emb.fit_transform(X, rel, group=group).shape == (200, 2)


def test_dataframe_with_categories(rng):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "x": rng.normal(size=200),
            "c": pd.Categorical(rng.choice(["a", "b", "c"], size=200)),
        }
    )
    emb = ForestSpectralEmbedding(n_components=2).fit(df)
    assert list(emb.feature_names_in_) == ["x", "c"]
    assert emb.transform(df.iloc[:5]).shape == (5, 2)
    with pytest.raises(ValueError, match="missing columns"):
        emb.transform(df[["x"]])


def test_nested_parameters_and_validation(rng):
    X, _ = _blobs(rng, 60)
    emb = ForestSpectralEmbedding(RandomTreesEmbedding(n_estimators=7))
    params = emb.get_params()
    assert params["estimator__n_estimators"] == 7
    assert "estimator__n_estimators" not in emb.get_params(deep=False)
    emb.set_params(estimator__max_depth=3, n_components=3)
    assert emb.estimator.max_depth == 3
    assert emb.n_components == 3
    assert emb.fit(X).transform(X).shape == (60, 3)
    with pytest.raises(TypeError, match="estimator must be"):
        ForestSpectralEmbedding(DensityForest()).fit(X)
    with pytest.raises(ValueError, match="n_components"):
        ForestSpectralEmbedding(n_components=0).fit(X)
    with pytest.raises(ValueError, match="diffusion_time"):
        ForestSpectralEmbedding(diffusion_time=-1.0).fit(X)
    # One stump has two leaves: one non-constant direction only.
    stump = RandomTreesEmbedding(n_estimators=1, max_depth=1)
    with pytest.warns(UserWarning, match="the last 1 of the 2 components are zero"):
        flat = ForestSpectralEmbedding(stump, n_components=2).fit(X)
    assert flat.eigenvalues_[1] == 0.0
    assert (flat.transform(X)[:, 1] == 0.0).all()
    with pytest.raises(bamboo_forest.NotFittedError):
        ForestSpectralEmbedding().transform(X)


def test_deterministic_across_threads(rng):
    X, _ = _blobs(rng, 400)
    one = ForestSpectralEmbedding(n_components=4, n_jobs=1).fit_transform(X)
    four = ForestSpectralEmbedding(n_components=4, n_jobs=4).fit_transform(X)
    np.testing.assert_array_equal(one, four)
