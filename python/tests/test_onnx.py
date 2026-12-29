"""ONNX export: checked by onnx and reproduced exactly by onnxruntime."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import bamboo_forest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def _run(model: Any, X: np.ndarray) -> np.ndarray:
    data = model.to_onnx()
    onnx.checker.check_model(onnx.load_from_string(data), full_check=True)
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    out = sess.run(["prediction"], {"X": np.ascontiguousarray(X, dtype=np.float64)})[0]
    return np.asarray(out)


def _data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = 800
    X = rng.normal(size=(n, 4))
    cat = rng.integers(0, 12, n).astype(np.float64)  # integer-coded categorical
    X = np.column_stack([X, cat])
    X[rng.uniform(size=X.shape) < 0.05] = np.nan  # missing values, incl. categories
    effect = rng.normal(size=12)
    signal = np.nan_to_num(X[:, 0]) + effect[np.nan_to_num(X[:, 4]).astype(int)]
    y_reg = signal + 0.1 * rng.normal(size=n)
    y_cls = np.digitize(signal, [-0.5, 0.5])
    return X, y_reg, y_cls


Case = tuple[Callable[[], Any], str, Callable[[Any, np.ndarray], np.ndarray]]
CASES: dict[str, Case] = {
    "forest_regressor": (
        lambda: bamboo_forest.RandomForestRegressor(n_estimators=8, categorical_features=[4]),
        "reg",
        lambda m, X: m.predict(X)[:, None],
    ),
    "forest_classifier": (
        lambda: bamboo_forest.RandomForestClassifier(n_estimators=8, categorical_features=[4]),
        "cls",
        lambda m, X: m.predict_proba(X),
    ),
    "boost_oblivious": (
        lambda: bamboo_forest.BoostRegressor(n_estimators=30, categorical_features=[4]),
        "reg",
        lambda m, X: m.predict(X)[:, None],
    ),
    "boost_leafwise_poisson": (
        lambda: bamboo_forest.BoostRegressor(
            n_estimators=30, growth="leafwise", loss="poisson", categorical_features=[4]
        ),
        "count",
        lambda m, X: m.predict(X)[:, None],
    ),
    "boost_multi_output": (
        lambda: bamboo_forest.BoostRegressor(
            n_estimators=30, cat_encoding="target", categorical_features=[4]
        ),
        "multi",
        lambda m, X: m.predict(X),
    ),
    "boost_multiclass": (
        lambda: bamboo_forest.BoostClassifier(n_estimators=30, categorical_features=[4]),
        "cls",
        lambda m, X: m.predict_proba(X),
    ),
    "isolation": (
        lambda: bamboo_forest.IsolationForest(
            n_estimators=30, contamination=0.1, categorical_features=[4]
        ),
        "reg",
        lambda m, X: m.score_samples(X)[:, None],
    ),
    "boost_binary": (
        lambda: bamboo_forest.BoostClassifier(n_estimators=30, categorical_features=[4]),
        "bin",
        lambda m, X: m.predict_proba(X)[:, 1:],
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_onnx_matches_predictions(name: str) -> None:
    make, target, predict = CASES[name]
    X, y_reg, y_cls = _data(np.random.default_rng(0))
    y = {
        "reg": y_reg,
        "count": np.round(np.abs(y_reg)),
        "cls": y_cls,
        "bin": (y_cls > 0).astype(int),
        "multi": np.column_stack([y_reg, np.abs(y_reg) - 1.0]),
    }[target]
    model = make().fit(X, y)
    np.testing.assert_allclose(_run(model, X), predict(model, X), rtol=1e-12, atol=1e-12)


def test_onnx_rejects_inexact_models() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    with pytest.raises(NotImplementedError, match="extended isolation"):
        bamboo_forest.IsolationForest(n_estimators=3, method="extended").fit(X).to_onnx()
    labels = np.array(["a", "b", "c", "d"] * 50, dtype=object)
    data = {"x": X[:, 0], "s": labels}
    with pytest.raises(NotImplementedError, match="encoded in Python"):
        bamboo_forest.RandomForestRegressor(n_estimators=3).fit(data, X[:, 1]).to_onnx()
    with pytest.raises(NotImplementedError, match="probabilistic"):
        bamboo_forest.ProbabilisticRegressor(n_estimators=3).fit(X, X[:, 1]).to_onnx()


def test_onnx_isolation_decision_function() -> None:
    X, _, _ = _data(np.random.default_rng(2))
    model = bamboo_forest.IsolationForest(n_estimators=20, contamination=0.05).fit(X)
    sess = ort.InferenceSession(model.to_onnx(), providers=["CPUExecutionProvider"])
    out = np.asarray(sess.run(["decision_function"], {"X": X})[0])[:, 0]
    np.testing.assert_allclose(out, model.decision_function(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("stats", [{}, {"cat_priors": (0, 0.5, 1), "cat_counter": True}])
def test_onnx_boosters_with_target_statistics(classifier: bool, stats: dict[str, Any]) -> None:
    rng = np.random.default_rng(3)
    n = 2000
    codes = rng.integers(0, 100, n).astype(np.float64)  # > 16 categories: statistics
    X = np.column_stack([rng.normal(size=n), codes, rng.integers(0, 40, n)]).astype(np.float64)
    X[rng.uniform(size=X.shape) < 0.05] = np.nan
    y = np.nan_to_num(X[:, 0]) + rng.normal(size=100)[np.nan_to_num(X[:, 1]).astype(int)]
    X_test = X[:50].copy()
    X_test[:4, 1] = [150.0, -3.0, 99.0, np.nan]  # unseen, negative, last, missing
    stats = {"cat_combinations": 1, **stats}  # both features would be combined
    if classifier:
        clf = bamboo_forest.BoostClassifier(n_estimators=30, categorical_features=[1, 2], **stats)
        clf.fit(X, y > 0)
        model, expected = clf, clf.predict_proba(X_test)[:, 1:]
    else:
        reg = bamboo_forest.BoostRegressor(n_estimators=30, categorical_features=[1, 2], **stats)
        reg.fit(X, y)
        model, expected = reg, reg.predict(X_test)[:, None]
    np.testing.assert_allclose(_run(model, X_test), expected, rtol=1e-12, atol=1e-12)
