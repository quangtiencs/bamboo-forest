"""Survival forests: curves, restricted means, concordance, persistence."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import SurvivalForest, concordance_index, importance


def _simulate(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exponential durations of rate ``exp(x0)``, independent censoring."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    rate = np.exp(x[:, 0])
    t = rng.exponential(1 / rate)
    c = rng.exponential(3.0, size=n)
    return x, np.minimum(t, c), t > c, rate


@pytest.fixture(scope="module")
def fitted() -> tuple[SurvivalForest, np.ndarray, np.ndarray, np.ndarray]:
    x, y, censored, _ = _simulate(2000, 0)
    return SurvivalForest(n_estimators=300).fit(x, y, censored), x, y, censored


def test_curves_follow_the_truth(fitted) -> None:
    sf, *_ = fitted
    x, _, _, rate = _simulate(300, 1)
    times = np.array([0.25, 0.5, 1.0, 2.0])
    s = sf.predict_survival(x, times)
    assert s.shape == (300, 4)
    truth = np.exp(-rate[:, None] * times)
    assert np.abs(s - truth).mean() < 0.06
    assert np.all(np.diff(s, axis=1) <= 0)
    h = sf.predict_cumulative_hazard(x, times)
    np.testing.assert_allclose(h, -np.log(s))
    full = sf.predict_survival(x[:3])
    assert full.shape == (3, sf.unique_times_.size)
    np.testing.assert_array_equal(sf.predict_survival(x[:3], [0.0]), 1.0)
    assert sf.predict_survival(x[:3], []).shape == (3, 0)
    assert sf.feature_importances_[0] == sf.feature_importances_.max()


def test_predict_and_score(fitted) -> None:
    sf, *_ = fitted
    x, y, censored, rate = _simulate(1000, 2)
    rmst = sf.predict(x)
    assert np.corrcoef(rmst, -rate)[0, 1] > 0.8
    c = sf.score(x, y, censored)
    oracle = concordance_index(y, rate, ~censored)
    assert 0.6 < c <= oracle + 0.02
    na = SurvivalForest(n_estimators=50, prediction_type="nelson-aalen").fit(x, y, censored)
    km = SurvivalForest(n_estimators=50).fit(x, y, censored)
    assert np.all(na.predict_survival(x[:20], [1.0]) >= km.predict_survival(x[:20], [1.0]) - 1e-12)


def test_concordance_index() -> None:
    assert concordance_index([1, 2, 3], [3, 2, 1]) == 1.0
    assert concordance_index([1, 2, 3], [1, 2, 3]) == 0.0
    assert concordance_index([1, 2, 3], [0, 0, 0]) == 0.5
    # A censored row only bounds the event time from below.
    assert concordance_index([1, 2], [0, 1], event=[False, True]) != concordance_index(
        [1, 2], [0, 1]
    )
    assert np.isnan(concordance_index([1.0, 2.0], [0, 1], event=[False, False]))
    with pytest.raises(ValueError, match="one value per row"):
        concordance_index([1, 2], [1, 2, 3])


def test_validation() -> None:
    x, y, _, _ = _simulate(100, 3)
    with pytest.raises(ValueError, match="non-negative"):
        SurvivalForest(n_estimators=5).fit(x, -y)
    with pytest.raises(ValueError, match="censored"):
        SurvivalForest(n_estimators=5).fit(x, y, censored=y)
    with pytest.raises(ValueError, match="event"):
        SurvivalForest(n_estimators=5).fit(x, y, np.ones(100, dtype=bool))
    with pytest.raises(ValueError, match="prediction_type"):
        SurvivalForest(n_estimators=5, prediction_type="cox").fit(x, y)
    with pytest.raises(bamboo_forest.NotFittedError):
        SurvivalForest().predict(x)


def test_persistence_and_determinism(tmp_path, fitted) -> None:
    sf, x, *_ = fitted
    path = tmp_path / "sf.bamboo"
    sf.save(path)
    back = bamboo_forest.load(path)
    assert isinstance(back, SurvivalForest)
    np.testing.assert_array_equal(back.predict_survival(x[:20]), sf.predict_survival(x[:20]))
    np.testing.assert_array_equal(back.unique_times_, sf.unique_times_)
    xs, ys, cs, _ = _simulate(400, 4)
    a = SurvivalForest(n_estimators=30, n_jobs=1).fit(xs, ys, cs).predict(xs)
    b = SurvivalForest(n_estimators=30, n_jobs=4).fit(xs, ys, cs).predict(xs)
    np.testing.assert_array_equal(a, b)
    assert sf.apply(x[:5]).shape == (5, sf.n_trees_)
    with pytest.raises(NotImplementedError, match="survival forests"):
        sf.to_onnx()


def test_column_names_and_mdi() -> None:
    pd = pytest.importorskip("pandas")
    x, y, censored, _ = _simulate(400, 6)
    frame = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "t": y, "c": censored})
    sf = SurvivalForest(n_estimators=20).fit(frame, "t", "c")
    assert list(sf.feature_names_in_) == ["x0", "x1"]
    again = SurvivalForest(n_estimators=20).fit(frame[["x0", "x1"]], y, censored)
    np.testing.assert_array_equal(sf.predict(frame), again.predict(frame[["x0", "x1"]]))
    mdi = importance.mdi(sf)
    np.testing.assert_allclose(mdi.importances_mean, sf.feature_importances_)
