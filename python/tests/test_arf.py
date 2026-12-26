"""Adversarial random forests: density, sampling, formats and persistence."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import AdversarialRandomForest, ForestSpectralEmbedding

pd = pytest.importorskip("pandas")


def _mixed(n: int, seed: int) -> pd.DataFrame:
    """Two clusters: correlated numbers, a category naming the cluster, missing values."""
    rng = np.random.default_rng(seed)
    k = rng.integers(0, 2, n)
    a = np.where(k == 0, -2.0, 2.0) + rng.normal(size=n)
    b = 0.8 * a + 0.6 * rng.normal(size=n)
    b[rng.random(n) < 0.1] = np.nan
    flip = rng.random(n) < 0.1
    c = np.where((k == 1) ^ flip, "high", "low")
    return pd.DataFrame({"a": a, "b": b, "c": pd.Categorical(c, categories=["high", "low"])})


@pytest.fixture(scope="module")
def fitted() -> tuple[AdversarialRandomForest, pd.DataFrame]:
    df = _mixed(3000, 0)
    return AdversarialRandomForest(n_estimators=30).fit(df), df


def test_samples_keep_the_joint_distribution(fitted):
    model, df = fitted
    s = model.sample(6000)
    assert list(s.columns) == ["a", "b", "c"]
    assert isinstance(s["c"].dtype, pd.CategoricalDtype)
    assert list(s["c"].cat.categories) == ["high", "low"]
    assert s["a"].notna().all()
    assert abs(s["b"].isna().mean() - df["b"].isna().mean()) < 0.02
    real, synth = df[["a", "b"]].corr().iloc[0, 1], s[["a", "b"]].corr().iloc[0, 1]
    assert abs(real - synth) < 0.05
    # The category follows the cluster, as in the data (90%).
    agree = np.mean((s["a"] > 0) == (s["c"] == "high"))
    assert agree > 0.82
    for col in ("a", "b"):
        assert abs(s[col].mean() - df[col].mean()) < 0.15
        assert abs(s[col].std() - df[col].std()) < 0.15


def test_density_scores_held_out_data(fitted):
    model, _ = fitted
    test = _mixed(2000, 1)
    ll = model.score_samples(test)
    assert np.isfinite(ll).all()
    assert np.allclose(model.density(test), np.exp(ll))
    assert model.score(test) == pytest.approx(ll.sum())
    # The forest beats the product of the marginals (each column independent).
    shuffled = test.copy()
    rng = np.random.default_rng(2)
    for col in shuffled:
        shuffled[col] = shuffled[col].to_numpy()[rng.permutation(len(test))]
    assert ll.mean() > model.score_samples(shuffled).mean() + 0.5
    assert model.accuracies_.shape == (model.n_iter_ + 1,)
    assert 0.0 <= model.accuracies_.min() <= model.accuracies_[0] <= 1.0
    assert model.apply(test.head(4)).shape == (4, 30)


def test_one_dimensional_density_integrates_to_one():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-3, 1, 1000), rng.exponential(1, 1000)])[:, None]
    model = AdversarialRandomForest(n_estimators=20).fit(x)
    grid = np.linspace(-30, 40, 200_001)
    dens = model.density(grid[:, None])
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=2e-3)


def test_sample_formats_and_seeds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    X[:, 2] = X[:, 0] + 0.1 * X[:, 2]
    model = AdversarialRandomForest(n_estimators=10).fit(X)
    s = model.sample(50)
    assert isinstance(s, np.ndarray)
    assert s.shape == (50, 3)
    assert s.dtype == np.float64
    np.testing.assert_array_equal(s, model.sample(50))
    np.testing.assert_array_equal(s, model.sample(50, random_state=model.random_state))
    assert not np.array_equal(s, model.sample(50, random_state=1))
    assert model.sample(0).shape == (0, 3)
    with pytest.raises(ValueError, match="n_samples"):
        model.sample(-1)
    # String labels in a numpy array: an object array of labels.
    labels = np.array(["x", "y", "z"], dtype=object)[rng.integers(0, 3, 400)]
    obj = np.column_stack([X[:, 0], labels]).astype(object)
    s = AdversarialRandomForest(n_estimators=5, categorical_features=[1]).fit(obj).sample(20)
    assert s.dtype == object
    assert set(s[:, 1]) <= {"x", "y", "z"}
    # A mapping of columns gives a mapping back.
    s = AdversarialRandomForest(n_estimators=5).fit({"u": X[:, 0], "v": labels}).sample(5)
    assert set(s) == {"u", "v"}
    assert set(s["v"]) <= {"x", "y", "z"}


def test_polars_and_arrow_samples():
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    df = _mixed(500, 3)
    frame = pl.from_pandas(df)
    s = AdversarialRandomForest(n_estimators=5).fit(frame).sample(10)
    assert isinstance(s, pl.DataFrame)
    assert s.columns == ["a", "b", "c"]
    assert s["c"].dtype == pl.Enum(["high", "low"])
    table = pa.Table.from_pandas(df, preserve_index=False)
    s = AdversarialRandomForest(n_estimators=5).fit(table).sample(10)
    assert isinstance(s, pa.Table)
    assert s.column_names == ["a", "b", "c"]


def test_persistence(fitted, tmp_path):
    model, df = fitted
    path = tmp_path / "arf.bamboo"
    model.save(path)
    for back in (bamboo_forest.load(path), pickle.loads(pickle.dumps(model))):
        assert isinstance(back, AdversarialRandomForest)
        np.testing.assert_array_equal(back.score_samples(df), model.score_samples(df))
        pd.testing.assert_frame_equal(back.sample(20), model.sample(20))
        np.testing.assert_array_equal(back.accuracies_, model.accuracies_)
    numeric = AdversarialRandomForest(n_estimators=5).fit(df[["a", "b"]])
    with pytest.raises(NotImplementedError, match="adversarial random forests"):
        numeric.to_onnx()


def test_missing_values_and_unseen_categories():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=600),
            "c": pd.Categorical(rng.choice(["p", "q"], 600)),
            "d": pd.Categorical(rng.choice(["p", "q", None], 600)),
        }
    )
    model = AdversarialRandomForest(n_estimators=10).fit(df)
    query = pd.DataFrame(
        {
            "x": [0.0, np.nan, 0.0, 0.0],
            "c": ["p", "p", "new", "p"],
            "d": ["p", "p", "p", "new"],
        }
    )
    ll = model.score_samples(query)
    assert np.isfinite(ll[0])
    # x and c have no missing training values: a missing or unseen value has
    # probability zero; d has, and an unseen category counts as missing.
    assert ll[1] == -np.inf
    assert ll[2] == -np.inf
    assert np.isfinite(ll[3])


def test_spectral_embedding_source(fitted):
    _, df = fitted
    emb = ForestSpectralEmbedding(AdversarialRandomForest(n_estimators=10), n_components=2)
    Z = emb.fit(df).transform(df)
    assert Z.shape == (len(df), 2)
    assert emb.estimator_.n_trees_ == 10
    # The clusters separate along the first component.
    k = (df["a"] > 0).to_numpy()
    assert abs(Z[k, 0].mean() - Z[~k, 0].mean()) > 2 * Z[:, 0].std() * 0.5


def test_validation():
    X = np.random.default_rng(0).normal(size=(40, 2))
    with pytest.raises(ValueError, match="delta"):
        AdversarialRandomForest(delta=0.5).fit(X)
    with pytest.raises(ValueError, match="smoothing"):
        AdversarialRandomForest(smoothing=-1.0).fit(X)
    with pytest.raises(ValueError, match="needs at least 60 samples"):
        AdversarialRandomForest(min_samples_leaf=30).fit(X)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        AdversarialRandomForest().fit(bad)
    with pytest.raises(bamboo_forest.NotFittedError):
        AdversarialRandomForest().sample(3)
    assert AdversarialRandomForest().get_params()["smoothing"] == 1.0
