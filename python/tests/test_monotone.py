"""Monotone constraints: guaranteed monotone predictions, input forms, validation."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 3))
    y = x[:, 0] + 0.8 * np.sin(3 * x[:, 0]) - x[:, 1] + 0.5 * x[:, 2] + 0.5 * rng.normal(size=2000)
    return x, y


def _profile(model, x: np.ndarray, feature: int, row: int = 0) -> np.ndarray:
    grid = np.linspace(-3, 3, 61)
    probe = np.repeat(x[row : row + 1], len(grid), axis=0)
    probe[:, feature] = grid
    return model.predict(probe)


ESTIMATORS = [
    lambda c: bamboo_forest.BoostRegressor(n_estimators=100, monotone_constraints=c),
    lambda c: bamboo_forest.BoostRegressor(
        n_estimators=100, growth="leafwise", monotone_constraints=c
    ),
    lambda c: bamboo_forest.RandomForestRegressor(n_estimators=20, monotone_constraints=c),
]


@pytest.mark.parametrize("make", ESTIMATORS)
def test_predictions_are_monotone(data, make):
    x, y = data
    m = make([1, -1, 0]).fit(x, y)
    for row in range(10):
        assert np.all(np.diff(_profile(m, x, 0, row)) >= -1e-12)
        assert np.all(np.diff(_profile(m, x, 1, row)) <= 1e-12)


def test_binary_classifier_probability_is_monotone(data):
    x, y = data
    m = bamboo_forest.BoostClassifier(n_estimators=100, monotone_constraints={0: 1}).fit(x, y > 0)
    grid = np.linspace(-3, 3, 61)
    probe = np.repeat(x[:1], len(grid), axis=0)
    probe[:, 0] = grid
    assert np.all(np.diff(m.predict_proba(probe)[:, 1]) >= -1e-12)


def test_poisson_rate_is_monotone():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(3000, 2))
    y = rng.poisson(np.exp(x[:, 0] + 0.3 * np.sin(12 * x[:, 0])))
    m = bamboo_forest.ProbabilisticRegressor(
        "poisson", n_estimators=200, monotone_constraints=[1, 0]
    ).fit(x, y)
    grid = np.linspace(0, 1, 50)
    probe = np.column_stack([grid, np.full(50, 0.5)])
    assert np.all(np.diff(m.predict(probe)) >= -1e-12)


def test_dataframe_names_and_unconstrained_categoricals():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "age": rng.uniform(18, 80, 1000),
            "region": pd.Categorical(rng.choice(["n", "s", "e"], 1000)),
        }
    )
    y = 0.05 * df["age"].to_numpy() + rng.normal(size=1000)
    m = bamboo_forest.BoostRegressor(n_estimators=50, monotone_constraints={"age": 1}).fit(df, y)
    probe = pd.DataFrame(
        {"age": np.linspace(18, 80, 40), "region": pd.Categorical(["n"] * 40, ["e", "n", "s"])}
    )
    assert np.all(np.diff(m.predict(probe)) >= -1e-12)
    with pytest.raises(ValueError, match="categorical"):
        bamboo_forest.BoostRegressor(monotone_constraints={"region": 1}).fit(df, y)


@pytest.mark.parametrize(
    ("constraints", "match"),
    [
        ([1, 0], "one per feature"),
        ([2, 0, 0], "-1, 0 or 1"),
        ({"nope": 1}, "unknown feature"),
        ({7: 1}, "no feature at index"),
    ],
)
def test_invalid_constraints(data, constraints, match):
    x, y = data
    with pytest.raises(ValueError, match=match):
        bamboo_forest.BoostRegressor(monotone_constraints=constraints).fit(x, y)


def test_multi_output_models_reject_constraints(data):
    x, y = data
    with pytest.raises(ValueError, match="single output"):
        bamboo_forest.BoostClassifier(monotone_constraints=[1, 0, 0]).fit(
            x, np.digitize(y, [-1, 1])
        )
    with pytest.raises(ValueError, match="single output"):
        bamboo_forest.ProbabilisticRegressor("normal", monotone_constraints=[1, 0, 0]).fit(x, y)
