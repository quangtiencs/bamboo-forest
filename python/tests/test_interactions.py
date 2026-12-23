"""Interaction constraints: paths stay inside one feature group."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import bamboo_forest


def _data(n: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    return x, x[:, 0] * x[:, 1] + x[:, 2] ** 2


ESTIMATORS: list[Any] = [
    bamboo_forest.RandomForestRegressor(n_estimators=20),
    bamboo_forest.BoostRegressor(n_estimators=100),
    bamboo_forest.BoostRegressor(n_estimators=100, growth="oblivious"),
    bamboo_forest.ProbabilisticRegressor(n_estimators=100),
]


@pytest.mark.parametrize("est", ESTIMATORS, ids=lambda e: repr(e))
def test_additive_model_has_no_cross_effects(est):
    x, y = _data()
    est.set_params(interaction_constraints=[[0, 1]])  # x2 alone
    est.fit(x, y)
    # f(x0, x1, x2) = g(x0, x1) + h(x2): a mixed difference in (x0, x2) is zero.
    base = x[:50].copy()
    a, b = base.copy(), base.copy()
    a[:, 0] += 1.0
    b[:, 2] += 1.0
    ab = a.copy()
    ab[:, 2] += 1.0
    f = est.predict  # the normal distribution's mean is its (additive) location
    np.testing.assert_allclose(f(ab) - f(a) - f(b) + f(base), 0.0, atol=1e-9)


def test_names_and_accuracy():
    pd = pytest.importorskip("pandas")
    x, y = _data()
    df = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]})
    free = bamboo_forest.BoostRegressor().fit(df[:2000], y[:2000]).score(df[2000:], y[2000:])
    model = bamboo_forest.BoostRegressor(interaction_constraints=[["a", "b"], ["c"]])
    constrained = model.fit(df[:2000], y[:2000]).score(df[2000:], y[2000:])
    assert constrained > free - 0.005
    additive = bamboo_forest.BoostRegressor(interaction_constraints=[["a"], ["b"], ["c"]])
    assert additive.fit(df[:2000], y[:2000]).score(df[2000:], y[2000:]) < 0.8


def test_classifier_and_validation():
    x, y = _data()
    clf = bamboo_forest.RandomForestClassifier(
        n_estimators=10, interaction_constraints=[[0], [1, 2]]
    )
    assert clf.fit(x, y > 0).score(x, y > 0) > 0.8
    with pytest.raises(ValueError, match="unknown feature"):
        bamboo_forest.BoostRegressor(interaction_constraints=[["zz"]]).fit(x, y)
    with pytest.raises(ValueError, match="no feature at index"):
        bamboo_forest.BoostRegressor(interaction_constraints=[[0, 5]]).fit(x, y)
    with pytest.raises(TypeError, match="sequence of feature groups"):
        bamboo_forest.BoostRegressor(interaction_constraints=[0, 1]).fit(x, y)
