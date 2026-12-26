"""Causal forests: effects, intervals, average effects, persistence."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import CausalForest, importance


def _simulate(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Confounded binary treatment, effect ``1 + x0``, prognostic term on x1."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    e = 0.3 + 0.4 * (x[:, 1] > 0)
    w = (rng.uniform(size=n) < e).astype(float)
    tau = 1.0 + x[:, 0]
    y = 2.0 * x[:, 1] + w * tau + 0.5 * rng.normal(size=n)
    return x, y, w, tau


@pytest.fixture(scope="module")
def fitted() -> tuple[CausalForest, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, y, w, tau = _simulate(2000, 0)
    return CausalForest(n_estimators=400).fit(x, y, w), x, y, w, tau


def test_effects_follow_the_truth_with_calibrated_intervals(fitted) -> None:
    cf, *_ = fitted
    x, _, _, tau = _simulate(500, 1)
    est, std = cf.predict(x, return_std=True)
    assert np.sqrt(np.mean((est - tau) ** 2)) < 0.25
    assert np.all(std > 0)
    lo, hi = cf.predict_interval(x, confidence=0.95).T
    assert np.mean((tau >= lo) & (tau <= hi)) > 0.7
    np.testing.assert_allclose(cf.predict(x), est)
    assert cf.feature_importances_[0] == cf.feature_importances_.max()


def test_average_effects_and_fitted_attributes(fitted) -> None:
    cf, _, y, _, tau = fitted
    for target in ("all", "treated", "control", "overlap"):
        est, se = cf.average_treatment_effect(target)
        assert abs(est - 1.0) < 4 * se + 0.05, target
    oob = cf.oob_prediction_
    assert oob.shape == (len(y),)
    assert np.all(np.isfinite(oob))
    assert np.corrcoef(oob, tau)[0, 1] > 0.8
    assert np.all((cf.treatment_hat_ > 0) & (cf.treatment_hat_ < 1))
    assert cf.y_hat_.shape == (len(y),)
    with pytest.raises(ValueError, match="target"):
        cf.average_treatment_effect("everyone")


def test_given_nuisances_are_used() -> None:
    x, y, w, _ = _simulate(400, 2)
    cf = CausalForest(n_estimators=50).fit(x, y, w, treatment_hat=np.full(len(y), 0.5))
    np.testing.assert_array_equal(cf.treatment_hat_, 0.5)
    assert not np.allclose(cf.y_hat_, 0.0)  # estimated
    both = CausalForest(n_estimators=50).fit(
        x, y, w, y_hat=np.zeros(len(y)), treatment_hat=w * 0 + 0.5
    )
    np.testing.assert_array_equal(both.y_hat_, 0.0)


def test_continuous_treatments_and_weights() -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, size=(1500, 2))
    w = x[:, 1] + rng.normal(size=1500)
    y = (2.0 + x[:, 0]) * w + rng.normal(size=1500)
    cf = CausalForest(n_estimators=200).fit(x, y, w, sample_weight=np.ones(1500))
    est = cf.predict(np.array([[-0.5, 0.0], [0.5, 0.0]]))
    np.testing.assert_allclose(est, [1.5, 2.5], atol=0.3)
    with pytest.raises(ValueError, match="binary"):
        cf.average_treatment_effect()


def test_validation() -> None:
    x, y, w, _ = _simulate(100, 4)
    with pytest.raises(ValueError, match="treatment"):
        CausalForest(n_estimators=10).fit(x, y, w[:50])
    with pytest.raises(ValueError, match="finite"):
        CausalForest(n_estimators=10).fit(x, y, np.where(w > 0, np.nan, 0.0))
    with pytest.raises(ValueError, match="sample_fraction"):
        CausalForest(n_estimators=10, sample_fraction=0.8).fit(x, y, w)
    cf = CausalForest(n_estimators=10, ci_group_size=1, sample_fraction=0.8).fit(x, y, w)
    with pytest.raises(ValueError, match="ci_group_size"):
        cf.predict(x, return_std=True)
    with pytest.raises(bamboo_forest.NotFittedError):
        CausalForest().predict(x)


def test_persistence_and_determinism(tmp_path, fitted) -> None:
    cf, x, *_ = fitted
    path = tmp_path / "cf.bamboo"
    cf.save(path)
    back = bamboo_forest.load(path)
    assert isinstance(back, CausalForest)
    np.testing.assert_array_equal(
        back.predict(x[:50], return_std=True), cf.predict(x[:50], return_std=True)
    )
    assert back.average_treatment_effect() == cf.average_treatment_effect()
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(cf)).oob_prediction_, cf.oob_prediction_
    )
    xs, ys, ws, _ = _simulate(300, 5)
    a = CausalForest(n_estimators=40, n_jobs=1).fit(xs, ys, ws).predict(xs)
    b = CausalForest(n_estimators=40, n_jobs=4).fit(xs, ys, ws).predict(xs)
    np.testing.assert_array_equal(a, b)
    assert cf.apply(x[:5]).shape == (5, cf.n_trees_)


def test_dataframe_with_categories() -> None:
    pd = pytest.importorskip("pandas")
    x, y, w, _ = _simulate(600, 6)
    df = pd.DataFrame({"a": x[:, 0], "b": pd.Categorical(np.where(x[:, 1] > 0, "hi", "lo"))})
    cf = CausalForest(n_estimators=50).fit(df, y, w)
    assert cf.feature_names_in_.tolist() == ["a", "b"]
    assert np.all(np.isfinite(cf.predict(df.head(20))))


def test_column_names_and_mdi() -> None:
    pd = pytest.importorskip("pandas")
    x, y, w, _ = _simulate(600, 4)
    frame = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "w": w, "y": y})
    cf = CausalForest(n_estimators=20).fit(frame, "y", "w")
    assert list(cf.feature_names_in_) == ["x0", "x1"]
    again = CausalForest(n_estimators=20).fit(frame[["x0", "x1"]], y, w)
    np.testing.assert_array_equal(cf.predict(frame), again.predict(frame[["x0", "x1"]]))
    mdi = importance.mdi(cf)
    np.testing.assert_allclose(mdi.importances_mean, cf.feature_importances_)


def test_treatment_without_variation_is_rejected() -> None:
    x, y, w, _ = _simulate(200, 5)
    with pytest.raises(ValueError, match="does not vary"):
        CausalForest(n_estimators=10).fit(x, y, np.ones_like(w))
    with pytest.raises(ValueError, match="does not vary"):
        CausalForest(n_estimators=10).fit(x, y, w, treatment_hat=w)
