"""Right-censored targets in probabilistic regression (survival analysis)."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo


def _survival(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 2))
    times = np.exp(1.0 + 1.5 * x[:, 0]) * rng.weibull(1.5, size=n)
    limits = rng.exponential(np.median(times) * 1.2, size=n)
    return x, np.minimum(times, limits), times > limits, times


@pytest.mark.parametrize("dist", ["weibull", "lognormal", "gamma", "loglogistic"])
def test_censored_likelihood_recovers_the_event_time_distribution(dist):
    x, y, cens, _ = _survival(6000)
    assert 0.4 < cens.mean() < 0.7
    grid = np.column_stack([np.linspace(0.05, 0.95, 5), np.full(5, 0.5)])
    true_median = np.exp(1.0 + 1.5 * grid[:, 0]) * np.log(2) ** (1 / 1.5)
    model = bamboo.ProbabilisticRegressor(dist, n_estimators=200)
    naive = model.fit(x, y).predict_quantiles(grid, 0.5).ravel()
    fitted = model.fit(x, y, censored=cens).predict_quantiles(grid, 0.5).ravel()
    err = np.mean(np.abs(fitted / true_median - 1))
    assert err < 0.15, (dist, fitted, true_median)
    assert err < 0.5 * np.mean(np.abs(naive / true_median - 1))


def test_no_censoring_equals_plain_fit_and_eval_set():
    x, y, cens, _ = _survival(2000)
    plain = bamboo.ProbabilisticRegressor("weibull", n_estimators=50).fit(x, y)
    none = bamboo.ProbabilisticRegressor("weibull", n_estimators=50)
    none.fit(x, y, censored=np.zeros(len(y), dtype=bool))
    np.testing.assert_array_equal(plain.predict(x), none.predict(x))
    # Censoring flags follow the automatic validation split and explicit eval sets.
    auto = bamboo.ProbabilisticRegressor("weibull", validation_fraction=0.2)
    auto.fit(x, y, censored=cens)
    assert auto.best_iteration_ is not None
    model = bamboo.ProbabilisticRegressor("weibull", early_stopping_rounds=5)
    model.fit(x[:1500], y[:1500], eval_set=(x[1500:], y[1500:], cens[1500:]), censored=cens[:1500])
    assert model.best_iteration_ is not None


def test_censoring_validation():
    x, y, cens, _ = _survival(200)
    model = bamboo.ProbabilisticRegressor("weibull", n_estimators=5)
    with pytest.raises(ValueError, match="shape"):
        model.fit(x, y, censored=cens[:10])
    with pytest.raises(ValueError, match="boolean"):
        model.fit(x, y, censored=np.full(len(y), 0.5))
    counts = np.round(y)
    with pytest.raises(ValueError, match="continuous distribution"):
        bamboo.ProbabilisticRegressor("poisson", n_estimators=5).fit(x, counts, censored=cens)
