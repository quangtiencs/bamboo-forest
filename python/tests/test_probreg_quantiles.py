"""CDF, quantiles and intervals of ProbabilisticRegressor against scipy.stats."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest

stats = pytest.importorskip("scipy.stats")


def _frozen(dist: str, params: dict[str, np.ndarray], i: int):
    p = {k: float(v[i]) for k, v in params.items()}
    match dist:
        case "normal":
            return stats.norm(p["loc"], p["scale"])
        case "lognormal":
            return stats.lognorm(p["sigma"], scale=np.exp(p["mu"]))
        case "laplace":
            return stats.laplace(p["loc"], p["scale"])
        case "student_t":
            return stats.t(3.0, p["loc"], p["scale"])
        case "logistic":
            return stats.logistic(p["loc"], p["scale"])
        case "loglogistic":
            return stats.fisk(1.0 / p["s"], scale=np.exp(p["mu"]))
        case "exponential":
            return stats.expon(scale=p["scale"])
        case "gamma":
            return stats.gamma(p["shape"], scale=1.0 / p["rate"])
        case "weibull":
            return stats.weibull_min(p["shape"], scale=p["scale"])
        case "beta":
            return stats.beta(p["alpha"], p["beta"])
        case "poisson":
            return stats.poisson(p["rate"])
        case "negative_binomial":
            r = 1.0 / p["alpha"]
            if r > 1e9:
                # scipy's nbinom loses ~1e-5 there; the Poisson limit is off by ~mu^2 / r.
                return stats.poisson(p["mu"])
            return stats.nbinom(r, r / (r + p["mu"]))
        case "inverse_gaussian":
            return stats.invgauss(p["mean"] / p["shape"], scale=p["shape"])
        case "lomax":
            return stats.lomax(p["shape"], scale=p["scale"])
        case "gumbel":
            return stats.gumbel_r(p["loc"], p["scale"])
    raise AssertionError(dist)


def _target(dist: str, rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    base = 1.0 + x[:, 0]
    match dist:
        case "beta":
            return rng.beta(1 + 2 * x[:, 0], 2)
        case "poisson" | "negative_binomial":
            return rng.poisson(2 * base).astype(float)
        case "normal" | "laplace" | "student_t" | "logistic" | "gumbel":
            return base + rng.normal(size=len(x))
        case "lomax":
            return base * rng.pareto(3.0, size=len(x))
    return base * rng.gamma(2.0, size=len(x))


DISTS = [
    "normal",
    "lognormal",
    "laplace",
    "student_t",
    "logistic",
    "loglogistic",
    "exponential",
    "gamma",
    "weibull",
    "beta",
    "poisson",
    "negative_binomial",
    "inverse_gaussian",
    "lomax",
    "gumbel",
]


@pytest.mark.parametrize("dist", DISTS)
def test_cdf_and_quantiles_match_scipy(dist):
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(400, 2))
    y = _target(dist, rng, x)
    m = bamboo_forest.ProbabilisticRegressor(dist, n_estimators=30, df=3.0).fit(x, y)
    params = m.predict_params(x[:5])
    levels = [0.05, 0.5, 0.95]
    q = m.predict_quantiles(x[:5], levels)
    cdf = m.predict_cdf(x[:5], y[:5])
    for i in range(5):
        ref = _frozen(dist, params, i)
        np.testing.assert_allclose(cdf[i], ref.cdf(y[i]), rtol=1e-7, atol=1e-12)
        np.testing.assert_allclose(q[i], ref.ppf(levels), rtol=1e-7, atol=1e-9)


def test_zero_inflated_poisson_quantiles():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(1000, 1))
    y = np.where(rng.uniform(size=1000) < 0.4, 0, rng.poisson(3 + 3 * x[:, 0])).astype(float)
    m = bamboo_forest.ProbabilisticRegressor("zero_inflated_poisson", n_estimators=50).fit(x, y)
    p = m.predict_params(x[:3])
    for i, row in enumerate(m.predict_quantiles(x[:3], [0.3, 0.5, 0.9])):
        pi, lam = p["zero_prob"][i], p["rate"][i]
        for level, k in zip([0.3, 0.5, 0.9], row, strict=True):
            at_k, below = (pi + (1 - pi) * stats.poisson(lam).cdf(j) for j in (k, k - 1))
            assert at_k >= level - 1e-12
            assert k == 0 or below < level


def test_interval_coverage_and_validation():
    rng = np.random.default_rng(2)
    x = rng.uniform(size=(4000, 1))
    y = rng.normal(loc=x[:, 0], scale=0.2 + x[:, 0])
    m = bamboo_forest.ProbabilisticRegressor("normal", n_estimators=200).fit(x[:3000], y[:3000])
    lo, hi = m.predict_interval(x[3000:], coverage=0.8).T
    inside = np.mean((y[3000:] >= lo) & (y[3000:] <= hi))
    assert 0.75 < inside < 0.85
    assert m.predict_quantiles(x[:4], 0.5).shape == (4,)
    np.testing.assert_allclose(m.predict_cdf(x[:4], m.predict_quantiles(x[:4], 0.3)), 0.3)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        m.predict_quantiles(x[:4], [0.5, 1.5])
    with pytest.raises(ValueError, match="coverage"):
        m.predict_interval(x[:4], coverage=1.0)


@pytest.mark.parametrize("dist", ["normal", "gamma", "weibull", "student_t", "poisson"])
def test_crps_matches_numerical_integration(dist):
    integrate = pytest.importorskip("scipy.integrate")
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(300, 2))
    y = _target(dist, rng, x)
    m = bamboo_forest.ProbabilisticRegressor(dist, n_estimators=30).fit(x, y)
    crps = m.crps(x[:5], y[:5])
    params = m.predict_params(x[:5])
    for i in range(5):
        f = _frozen(dist, params, i)
        lo, hi = f.ppf(1e-9), f.ppf(1 - 1e-9)
        if dist == "poisson":
            k = np.arange(0, hi + 1)
            ref = float(np.sum((f.cdf(k) - (k >= y[i])) ** 2))
        else:
            left = integrate.quad(lambda t, f=f: f.cdf(t) ** 2, lo, y[i], limit=200)[0]
            right = integrate.quad(lambda t, f=f: f.sf(t) ** 2, y[i], hi, limit=200)[0]
            ref = left + right
        assert crps[i] == pytest.approx(ref, rel=0.02, abs=1e-3), (i, crps[i], ref)


def test_zero_inflated_negative_binomial():
    rng = np.random.default_rng(3)
    n = 6000
    x = rng.uniform(size=(n, 1))
    mu, alpha = 2 + 4 * x[:, 0], 0.7
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    y = np.where(rng.uniform(size=n) < 0.5 - 0.3 * x[:, 0], 0, counts).astype(float)
    tr, te = slice(0, 4000), slice(4000, None)
    nll = {}
    for dist in ("zinb", "zero_inflated_poisson", "negative_binomial"):
        m = bamboo_forest.ProbabilisticRegressor(dist, n_estimators=300).fit(x[tr], y[tr])
        nll[dist] = -m.score(x[te], y[te])
    assert nll["zinb"] < nll["negative_binomial"] - 0.01
    assert nll["zinb"] < nll["zero_inflated_poisson"] - 0.05
    m = bamboo_forest.ProbabilisticRegressor("zinb", n_estimators=300).fit(x[tr], y[tr])
    assert m.param_names_ == ["zero_prob", "mu", "alpha"]
    p = m.predict_params(x[:3])
    for i, row in enumerate(m.predict_quantiles(x[:3], [0.3, 0.5, 0.9])):
        pi, mu_i, a = p["zero_prob"][i], p["mu"][i], p["alpha"][i]
        nb = stats.nbinom(1 / a, 1 / (1 + a * mu_i))
        np.testing.assert_allclose(m.predict(x[i : i + 1])[0], (1 - pi) * mu_i, rtol=1e-12)
        for level, k in zip([0.3, 0.5, 0.9], row, strict=True):
            at_k, below = (pi + (1 - pi) * nb.cdf(j) for j in (k, k - 1))
            assert at_k >= level - 1e-12
            assert k == 0 or below < level


def test_hurdle_gamma_separates_zeros_from_amounts():
    rng = np.random.default_rng(5)
    n = 8000
    x = rng.uniform(size=(n, 3))
    pi = 1 / (1 + np.exp(-(1.5 - 3 * x[:, 0])))
    mean = np.exp(1 + 1.5 * x[:, 1])
    y = np.where(rng.uniform(size=n) < pi, 0.0, rng.gamma(2.0, mean / 2.0))
    tr, te = slice(0, 6000), slice(6000, None)
    nll = {}
    for dist, kw in [("hurdle_gamma", {}), ("hurdle_lognormal", {}), ("tweedie", {})]:
        m = bamboo_forest.ProbabilisticRegressor(dist, n_estimators=300, **kw).fit(x[tr], y[tr])
        nll[dist] = -m.score(x[te], y[te])
    assert nll["hurdle_gamma"] < nll["hurdle_lognormal"] < nll["tweedie"]
    m = bamboo_forest.ProbabilisticRegressor("hurdle_gamma", n_estimators=300).fit(x[tr], y[tr])
    assert m.param_names_ == ["zero_prob", "shape", "rate"]
    p = m.predict_params(x[te])
    assert np.mean(np.abs(p["zero_prob"] - pi[te])) < 0.04
    assert abs(np.median(p["shape"]) / 2.0 - 1) < 0.1
    pi0, a, b = p["zero_prob"][:3], p["shape"][:3], p["rate"][:3]
    np.testing.assert_allclose(m.predict(x[te][:3]), (1 - pi0) * a / b, rtol=1e-12)
    for i, row in enumerate(m.predict_quantiles(x[te][:3], [0.1, 0.5, 0.9])):
        for level, q in zip([0.1, 0.5, 0.9], row, strict=True):
            if level <= pi0[i]:
                assert q == 0.0
            else:
                g = stats.gamma(a[i], scale=1 / b[i]).cdf(q)
                assert pi0[i] + (1 - pi0[i]) * g == pytest.approx(level, abs=1e-8)


def _tweedie_sample(rng: np.random.Generator, mu: np.ndarray, phi: float, p: float) -> np.ndarray:
    """Compound Poisson-gamma draws with mean ``mu`` and variance ``phi mu^p``."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    shape, scale = (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)
    n = rng.poisson(lam)
    return np.where(n > 0, rng.gamma(np.maximum(n, 1) * shape, scale), 0.0)


@pytest.mark.parametrize("power", [1.3, 1.7])
def test_tweedie_recovers_mean_and_dispersion(power):
    rng = np.random.default_rng(4)
    x = rng.uniform(size=(12000, 2))
    y = _tweedie_sample(rng, np.exp(-1 + 2 * x[:, 0]), 1.2, power)
    m = bamboo_forest.ProbabilisticRegressor("tweedie", tweedie_power=power, n_estimators=300)
    m.fit(x, y)
    test = rng.uniform(size=(2000, 2))
    fitted = m.predict_params(test)
    assert np.mean(np.abs(fitted["mu"] / np.exp(-1 + 2 * test[:, 0]) - 1)) < 0.06
    assert abs(np.median(fitted["dispersion"]) / 1.2 - 1) < 0.08
    grid = np.column_stack([[0.1, 0.5, 0.9], [0.5, 0.5, 0.5]])
    p = m.predict_params(grid)
    np.testing.assert_allclose(m.predict(grid), p["mu"], rtol=1e-12)
    # The point mass at zero: P(Y = 0) = exp(-lambda), quantiles below it are 0.
    lam = p["mu"] ** (2 - power) / (p["dispersion"] * (2 - power))
    np.testing.assert_allclose(m.predict_cdf(grid, np.zeros(3)), np.exp(-lam), rtol=1e-10)
    q = m.predict_quantiles(grid, [0.5 * np.exp(-lam[0]), 0.9])
    assert q[0, 0] == 0
    assert np.all(q[:, 1] > 0)
    np.testing.assert_allclose(m.predict_cdf(grid, q[:, 1]), 0.9, atol=1e-7)
    assert np.all(m.crps(grid, np.ones(3)) > 0)
    with pytest.raises(ValueError, match="power"):
        bamboo_forest.ProbabilisticRegressor("tweedie", tweedie_power=2.5).fit(x, y)
