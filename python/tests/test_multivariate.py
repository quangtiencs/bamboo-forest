import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import ProbabilisticRegressor


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 3))
    rho = 0.8 * x[:, 0]
    s1 = 0.5 + 0.4 * (x[:, 1] > 0)
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(size=n)
    y = np.column_stack([2 * x[:, 2] + s1 * z1, -x[:, 2] + 0.7 * z2])
    return x, y, rho


@pytest.mark.parametrize("dist", ["multivariate_normal", "multivariate_student_t"])
def test_learns_a_correlation_that_depends_on_x(dist):
    x, y, _ = _data(5000)
    xv, yv, rho = _data(1000, seed=1)
    m = ProbabilisticRegressor(dist, df=10).fit(x, y)
    assert m.n_outputs_ == 2
    mean, cov = m.predict(xv), m.predict_covariance(xv)
    assert mean.shape == (1000, 2)
    assert cov.shape == (1000, 2, 2)
    np.testing.assert_allclose(cov, cov.transpose(0, 2, 1))
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    np.testing.assert_allclose(m.predict_variance(xv), np.diagonal(cov, axis1=1, axis2=2))
    r = cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])
    assert np.mean(np.abs(r - rho)) < 0.1
    # The joint model beats independent univariate normals.
    independent = sum(
        ProbabilisticRegressor("normal").fit(x, y[:, j]).score(xv, yv[:, j]) for j in range(2)
    )
    assert m.score(xv, yv) > independent + 0.03
    params = m.predict_params(xv)
    names = ["loc[0]", "loc[1]"] + [
        f"{'cov' if 'normal' in dist else 'scale'}[{a}]" for a in ("0,0", "1,0", "1,1")
    ]
    assert m.param_names_ == names
    np.testing.assert_allclose(params["loc[1]"], mean[:, 1])


def test_three_outputs_persistence_and_errors(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(800, 2))
    a = rng.normal(size=(3, 3))
    y = x[:, :1] + rng.normal(size=(800, 3)) @ a
    m = ProbabilisticRegressor("multivariate_student_t", n_estimators=50).fit(x, y)
    cov = m.predict_covariance(x[:5])
    assert cov.shape == (5, 3, 3)
    path = tmp_path / "mv.bamboo_forest"
    m.save(path)
    loaded = bamboo_forest.load(path)
    assert isinstance(loaded, ProbabilisticRegressor)
    np.testing.assert_array_equal(loaded.predict_covariance(x), m.predict_covariance(x))
    assert loaded.log_likelihood(x, y).shape == (800,)
    with pytest.raises(ValueError, match="univariate"):
        m.predict_quantiles(x, 0.5)
    with pytest.raises(ValueError, match="2-D"):
        ProbabilisticRegressor("multivariate_normal").fit(x, y[:, 0])
    with pytest.raises(ValueError, match="multivariate"):
        ProbabilisticRegressor("normal").fit(x, y)
