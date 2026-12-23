import numpy as np
import pytest
from sklearn.datasets import make_classification

import bamboo_forest
from bamboo_forest import BoostRegressor, RandomForestClassifier, RandomForestRegressor


def _knn_accuracy(prox, y, k=10):
    p = np.nan_to_num(prox, nan=-1.0)
    np.fill_diagonal(p, -1.0)
    idx = np.argsort(-p, axis=1)[:, :k]
    return float(np.mean((y[idx].mean(axis=1) > 0.5) == y))


def test_oob_proximities_are_honest():
    X, y = make_classification(
        n_samples=800, n_features=20, n_informative=5, flip_y=0.1, random_state=0
    )
    rf = RandomForestClassifier(n_estimators=200, oob_score=True).fit(X, y)
    inbag, oob = rf.proximity(X), rf.proximity(X, oob=True)
    assert oob.shape == (800, 800)
    np.testing.assert_allclose(oob, oob.T)
    np.testing.assert_array_equal(np.diag(oob), 1.0)
    assert np.all((oob >= 0) & (oob <= 1))
    # Training rows look closer in bag: a nearest-neighbour vote on in-bag
    # proximities overstates accuracy, the out-of-bag one matches the OOB score.
    acc_in, acc_oob = _knn_accuracy(inbag, y), _knn_accuracy(oob, y)
    assert acc_in > rf.oob_score_ + 0.02
    assert abs(acc_oob - rf.oob_score_) < 0.03
    # Against new rows only the training row must be out of bag.
    new = rf.proximity(X, X[:7], oob=True)
    assert new.shape == (800, 7)
    assert np.all((new >= 0) & (new <= 1))


def test_oob_proximity_errors_and_persistence(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] + rng.normal(size=300)
    rf = RandomForestRegressor(n_estimators=30).fit(X, y)
    path = tmp_path / "rf.bamboo_forest"
    rf.save(path)
    loaded = bamboo_forest.load(path)
    assert isinstance(loaded, RandomForestRegressor)
    np.testing.assert_array_equal(loaded.proximity(X, oob=True), rf.proximity(X, oob=True))
    with pytest.raises(ValueError, match="training rows"):
        rf.proximity(X[:10], oob=True)
    with pytest.raises(ValueError, match="subsample"):
        RandomForestRegressor(n_estimators=5, bootstrap=False).fit(X, y).proximity(X, oob=True)
    with pytest.raises(ValueError, match="random forest"):
        BoostRegressor(n_estimators=5).fit(X, y).proximity(X, oob=True)
    # Subsampling without replacement also leaves rows out of bag.
    sub = RandomForestRegressor(n_estimators=100, bootstrap=False, max_samples=0.5).fit(X, y)
    assert np.isfinite(sub.proximity(X, oob=True)).all()
