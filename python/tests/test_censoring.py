"""Right-censored targets in probabilistic regression (survival analysis)."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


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
    model = bamboo_forest.ProbabilisticRegressor(dist, n_estimators=200)
    naive = model.fit(x, y).predict_quantiles(grid, 0.5).ravel()
    fitted = model.fit(x, y, censored=cens).predict_quantiles(grid, 0.5).ravel()
    err = np.mean(np.abs(fitted / true_median - 1))
    assert err < 0.15, (dist, fitted, true_median)
    assert err < 0.5 * np.mean(np.abs(naive / true_median - 1))


def test_no_censoring_equals_plain_fit_and_eval_set():
    x, y, cens, _ = _survival(2000)
    plain = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=50).fit(x, y)
    none = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=50)
    none.fit(x, y, censored=np.zeros(len(y), dtype=bool))
    np.testing.assert_array_equal(plain.predict(x), none.predict(x))
    # Censoring flags follow the automatic validation split and explicit eval sets.
    auto = bamboo_forest.ProbabilisticRegressor("weibull", validation_fraction=0.2)
    auto.fit(x, y, censored=cens)
    assert auto.best_iteration_ is not None
    model = bamboo_forest.ProbabilisticRegressor("weibull", early_stopping_rounds=5)
    model.fit(x[:1500], y[:1500], eval_set=(x[1500:], y[1500:], cens[1500:]), censored=cens[:1500])
    assert model.best_iteration_ is not None


def test_censoring_validation():
    x, y, cens, _ = _survival(200)
    model = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=5)
    with pytest.raises(ValueError, match="shape"):
        model.fit(x, y, censored=cens[:10])
    with pytest.raises(ValueError, match="boolean"):
        model.fit(x, y, censored=np.full(len(y), 0.5))
    counts = np.round(y)
    with pytest.raises(ValueError, match="continuous distribution"):
        bamboo_forest.ProbabilisticRegressor("poisson", n_estimators=5).fit(
            x, counts, censored=cens
        )


def _visits(times: np.ndarray, step: float, last: float) -> tuple[np.ndarray, np.ndarray]:
    """Event times seen only at visits every ``step`` up to ``last``: intervals
    ``(k step, (k + 1) step]``, left-censored before the first visit (``y = 0``),
    right-censored after the last one."""
    k = np.floor(times / step)
    lo = k * step
    hi = np.where(lo >= last, np.inf, lo + step)
    return np.minimum(lo, last), hi


def test_interval_and_left_censoring_from_periodic_visits():
    x, _, _, times = _survival(6000, seed=1)
    lo, hi = _visits(times, step=3.0, last=9.0)
    assert (lo == 0).mean() > 0.1
    assert (hi == np.inf).mean() > 0.02
    grid = np.column_stack([np.linspace(0.05, 0.95, 5), np.full(5, 0.5)])
    true_median = np.exp(1.0 + 1.5 * grid[:, 0]) * np.log(2) ** (1 / 1.5)
    model = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=200)
    fitted = model.fit(x, lo, y_upper=hi).predict_quantiles(grid, 0.5).ravel()
    err = np.mean(np.abs(fitted / true_median - 1))
    # Imputing midpoints (the last visit for right-censored rows) is biased.
    mid = np.where(np.isinf(hi), lo, 0.5 * (lo + hi))
    naive = model.fit(x, mid).predict_quantiles(grid, 0.5).ravel()
    assert err < 0.1, (fitted, true_median)
    assert err < 0.6 * np.mean(np.abs(naive / true_median - 1))


def test_y_upper_generalises_censored_flags_and_left_censoring():
    x, y, cens, _ = _survival(1500)
    flags = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=30).fit(
        x, y, censored=cens
    )
    upper = np.where(cens, np.inf, y)
    bounds = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=30).fit(
        x, y, y_upper=upper
    )
    np.testing.assert_array_equal(flags.predict(x), bounds.predict(x))
    # Left censoring on the real line: y = -inf, upper = a detection limit.
    rng = np.random.default_rng(0)
    z = rng.normal(2.0, 1.0, size=4000)
    limit = 1.5
    lo = np.where(z < limit, -np.inf, z)
    up = np.where(z < limit, limit, z)
    xs = np.zeros((len(z), 1))
    m = bamboo_forest.ProbabilisticRegressor("normal", n_estimators=1).fit(xs, lo, y_upper=up)
    params = m.predict_params(xs[:1])
    assert abs(params["loc"][0] - 2.0) < 0.06
    assert abs(params["scale"][0] - 1.0) < 0.06
    # Early stopping with bounds on the validation data.
    es = bamboo_forest.ProbabilisticRegressor("weibull", early_stopping_rounds=5)
    es.fit(x[:1000], y[:1000], eval_set=(x[1000:], y[1000:], None, upper[1000:]))
    assert es.best_iteration_ is not None


def test_interval_censoring_validation():
    x, y, cens, _ = _survival(200)
    model = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=5)
    with pytest.raises(ValueError, match="not both"):
        model.fit(x, y, censored=cens, y_upper=y + 1)
    with pytest.raises(ValueError, match=">= y"):
        model.fit(x, y, y_upper=y - 1)
    with pytest.raises(ValueError, match="shape"):
        model.fit(x, y, y_upper=y[:5])
    with pytest.raises(ValueError, match="outside the support"):
        model.fit(x, y - 1e3, y_upper=y - 1e3 + 1)
    with pytest.raises(ValueError, match="2 to 4"):
        model.fit(x, y, eval_set=(x, y, None, y, None))
