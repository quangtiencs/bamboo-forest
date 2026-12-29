import numpy as np
import pytest

from bamboo_forest import BoostRegressor, RandomForestRegressor


def _tree(**kw):
    return RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, **kw)


def test_exact_binning_separates_every_value():
    rng = np.random.default_rng(0)
    X = rng.permutation(3000).astype(float)[:, None]
    y = rng.normal(size=3000)
    exact = _tree(binning="exact").fit(X, y)
    np.testing.assert_allclose(exact.predict(X), y)
    binned = _tree().fit(X, y)
    assert len(np.unique(binned.predict(X))) <= 255


def test_max_bins_per_feature():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 2))
    y = X[:, 0] + X[:, 1]
    m = _tree(max_bins={0: 4}).fit(X, y)
    # Feature 0 alone on a grid: only 4 bins, so at most 4 distinct predictions.
    grid = np.column_stack([np.linspace(-3, 3, 200), np.zeros(200)])
    assert len(np.unique(m.predict(grid))) <= 4
    # Feature 1 keeps the default.
    grid = np.column_stack([np.zeros(200), np.linspace(-3, 3, 200)])
    assert len(np.unique(m.predict(grid))) > 50
    with pytest.raises(ValueError, match="unknown feature"):
        _tree(max_bins={"nope": 4}).fit(X, y)
    with pytest.raises(ValueError, match=">= 2"):
        _tree(max_bins={0: 1}).fit(X, y)


@pytest.mark.parametrize("binning", ["quantile", "greedy_logsum", "uniform", "kmeans"])
def test_point_masses_isolate_zeros(binning):
    rng = np.random.default_rng(2)
    n = 4000
    x = np.where(rng.random(n) < 0.7, 0.0, rng.lognormal(0, 1, n))
    x *= np.where(rng.random(n) < 0.5, -1, 1)
    y = (x == 0).astype(float)
    m = _tree(max_depth=2, binning=binning, max_bins=16).fit(x[:, None], y)
    # Two splits isolate exactly the zeros, even from their nearest neighbours.
    near = [[0.0], [np.min(x[x > 0])], [np.max(x[x < 0])]]
    np.testing.assert_allclose(m.predict(np.array(near)), [1, 0, 0])


def test_point_masses_help_zero_inflated_features():
    rng = np.random.default_rng(0)
    n = 12000
    X = np.where(rng.random((n, 3)) < 0.75, 0.0, rng.lognormal(0, 1.5, (n, 3)))
    y = np.sin(3 * np.log1p(X[:, 0])) + np.log1p(X[:, 1]) + 0.3 * rng.normal(size=n)
    Xt, yt, Xv, yv = X[:9000], y[:9000], X[9000:], y[9000:]

    def rmse(point_masses):
        m = BoostRegressor(n_estimators=200, max_bins=32, point_masses=point_masses)
        return np.sqrt(np.mean((m.fit(Xt, yt).predict(Xv) - yv) ** 2))

    assert rmse(True) < rmse(False) * 0.95
