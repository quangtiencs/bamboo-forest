import pickle
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, make_classification
from sklearn.ensemble import RandomForestClassifier as SkRFC
from sklearn.ensemble import RandomForestRegressor as SkRFR
from sklearn.model_selection import train_test_split

import bamboo_forest
from bamboo_forest import RandomForestClassifier, RandomForestRegressor


@pytest.mark.parametrize("loader", [load_breast_cancer, load_iris])
def test_classifier_matches_sklearn(loader):
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    ours = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    ref = SkRFC(n_estimators=200, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.03, (ours, ref)


def test_regressor_matches_sklearn():
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    ours = RandomForestRegressor(n_estimators=200, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    ref = SkRFR(n_estimators=200, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.03, (ours, ref)


def test_proba_and_labels():
    X, y = make_classification(n_samples=300, random_state=0)
    labels = np.where(y == 1, "yes", "no")
    clf = RandomForestClassifier(n_estimators=20).fit(X, labels)
    p = clf.predict_proba(X)
    assert p.shape == (300, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert set(clf.predict(X)) <= {"yes", "no"}
    assert clf.classes_.tolist() == ["no", "yes"]
    assert clf.feature_importances_.shape == (20,)
    assert clf.apply(X).shape == (300, 20)


def test_oob_score():
    X, y = make_classification(n_samples=500, random_state=1)
    clf = RandomForestClassifier(n_estimators=50, oob_score=True).fit(X, y)
    assert 0.7 < clf.oob_score_ <= 1.0
    with pytest.raises(AttributeError):
        _ = RandomForestClassifier(n_estimators=5).fit(X, y).oob_score_


def test_multioutput_regression(rng):
    X = rng.normal(size=(400, 3))
    Y = np.column_stack([X[:, 0], X[:, 1] * 2])
    reg = RandomForestRegressor(n_estimators=30).fit(X, Y)
    assert reg.predict(X).shape == (400, 2)
    assert reg.score(X, Y) > 0.9


def test_determinism_across_threads():
    X, y = make_classification(n_samples=400, random_state=2)
    a = RandomForestClassifier(n_estimators=16, n_jobs=1, random_state=3).fit(X, y)
    b = RandomForestClassifier(n_estimators=16, n_jobs=4, random_state=3).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_variants_run():
    X, y = make_classification(n_samples=300, random_state=0)
    kws: list[dict[str, Any]] = [
        {"splitter": "random", "bootstrap": False},
        {"honest": True},
        {"growth": "leafwise", "max_leaf_nodes": 16},
        {"growth": "oblivious", "max_depth": 6},
        {"binning": "greedy_logsum", "max_bins": 32},
        {"max_samples": 0.5, "min_impurity_decrease": 1e-3},
    ]
    for kw in kws:
        assert RandomForestClassifier(n_estimators=10, **kw).fit(X, y).score(X, y) > 0.8, kw


def test_missing_values(rng):
    X = rng.normal(size=(500, 2))
    y = (X[:, 0] > 0).astype(int)
    X[rng.random(500) < 0.2, 0] = np.nan
    y[np.isnan(X[:, 0])] = 1  # missingness is informative
    clf = RandomForestClassifier(n_estimators=30).fit(X, y)
    assert clf.score(X, y) > 0.95


def test_params_clone_and_persistence(tmp_path):
    X, y = make_classification(n_samples=200, random_state=0)
    clf = RandomForestClassifier(n_estimators=7, max_depth=4)
    assert clf.get_params()["max_depth"] == 4
    c2 = clone(clf)
    assert c2.get_params() == clf.get_params()
    clf.fit(X, y)
    expected = clf.predict_proba(X)
    restored = pickle.loads(pickle.dumps(clf))
    np.testing.assert_array_equal(restored.predict_proba(X), expected)
    path = tmp_path / "model.bamboo_forest"
    clf.save(path)
    loaded = bamboo_forest.load(path)
    assert isinstance(loaded, RandomForestClassifier)
    np.testing.assert_array_equal(loaded.predict_proba(X), expected)
    assert loaded.get_params() == clf.get_params()


def test_unknown_parameter_is_rejected():
    X, y = make_classification(n_samples=50, random_state=0)
    with pytest.raises(ValueError, match="invalid parameter"):
        RandomForestClassifier().set_params(foo=1)
    with pytest.raises(ValueError, match="growth"):
        RandomForestClassifier(growth="sideways").fit(X, y)


def test_not_fitted():
    with pytest.raises(bamboo_forest.NotFittedError):
        RandomForestClassifier().predict(np.zeros((2, 2)))


def test_feature_count_mismatch():
    X, y = make_classification(n_samples=50, n_features=5, random_state=0)
    clf = RandomForestClassifier(n_estimators=3).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        clf.predict(X[:, :4])


def test_multi_output_oob_score_averages_targets() -> None:
    # Two targets on very different scales: a pooled R² would follow the large
    # (noisy) one; scikit-learn averages the per-target R².
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    Y = np.column_stack([X[:, 0], 100 * X[:, 1] + 300 * rng.normal(size=1500)])
    ours = RandomForestRegressor(n_estimators=100, oob_score=True).fit(X, Y).oob_score_
    ref = SkRFR(n_estimators=100, oob_score=True, random_state=0).fit(X, Y).oob_score_
    assert abs(ours - ref) < 0.03, (ours, ref)
