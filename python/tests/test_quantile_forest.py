"""Quantile regression forests (``store_leaf_targets``)."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 2))
    # Skewed, heteroscedastic noise: no Gaussian assumption holds.
    y = 3 * x[:, 0] + (0.2 + x[:, 0]) * rng.exponential(size=n)
    return x, y


def test_intervals_have_the_requested_coverage():
    x, y = _data(6000, 0)
    xt, yt = _data(3000, 1)
    qrf = bamboo_forest.RandomForestRegressor(
        n_estimators=100, min_samples_leaf=10, store_leaf_targets=True
    ).fit(x, y)
    for coverage in (0.5, 0.8, 0.9):
        lo, hi = qrf.predict_interval(xt, coverage).T
        inside = np.mean((lo <= yt) & (yt <= hi))
        assert abs(inside - coverage) < 0.05, (coverage, inside)
    q = qrf.predict_quantiles(xt[:10], [0.1, 0.5, 0.9])
    assert q.shape == (10, 3)
    assert np.all(np.diff(q, axis=1) >= 0)
    assert qrf.predict_quantiles(xt[:10], 0.5).shape == (10,)


def test_persistence_and_errors(tmp_path):
    x, y = _data(500, 2)
    qrf = bamboo_forest.RandomForestRegressor(n_estimators=10, store_leaf_targets=True).fit(x, y)
    path = tmp_path / "qrf.bamboo_forest"
    qrf.save(path)
    again = bamboo_forest.load(path)
    assert isinstance(again, bamboo_forest.RandomForestRegressor)
    np.testing.assert_array_equal(again.predict_quantiles(x, 0.3), qrf.predict_quantiles(x, 0.3))
    plain = bamboo_forest.RandomForestRegressor(n_estimators=5).fit(x, y)
    with pytest.raises(ValueError, match="store_leaf_targets"):
        plain.predict_quantiles(x, 0.5)
    with pytest.raises(ValueError, match="levels"):
        qrf.predict_quantiles(x, 1.5)


def test_sample_weights_shift_the_quantiles():
    rng = np.random.default_rng(3)
    x = np.zeros((1000, 1))
    y = rng.normal(size=1000)
    w = np.where(y > 0, 10.0, 1.0)
    qrf = bamboo_forest.RandomForestRegressor(n_estimators=20, store_leaf_targets=True)
    unweighted = qrf.fit(x, y).predict_quantiles(x[:1], 0.5)[0]
    weighted = qrf.fit(x, y, sample_weight=w).predict_quantiles(x[:1], 0.5)[0]
    assert weighted > unweighted + 0.4
