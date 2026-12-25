"""training_history_: losses and eval metric after each iteration."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

import bamboo_forest
from bamboo_forest import TrainingHistory


@pytest.fixture(scope="module")
def binary():
    rng = np.random.default_rng(0)
    X = rng.random((1500, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.6 * rng.random(1500) > 1.0).astype(int)
    return X[:1000], y[:1000], X[1000:], y[1000:]


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def test_classifier_with_an_eval_metric_and_early_stopping(binary):
    X, y, Xv, yv = binary
    model = bamboo_forest.BoostClassifier(
        n_estimators=800, learning_rate=0.3, early_stopping_rounds=30, eval_metric="auc"
    ).fit(X, y, eval_set=(Xv, yv))
    h = model.training_history_
    assert isinstance(h, TrainingHistory)
    assert (h.loss, h.metric) == ("log_loss", "auc")
    assert not h.loss_higher_is_better
    assert h.metric_higher_is_better
    assert h.validation_loss is not None
    assert h.validation_metric is not None
    n = h.n_iterations
    assert len(h) == n == len(h.train_loss) == len(h.validation_loss) < 800
    result = model.evals_result_
    assert list(result) == ["train", "validation"]
    assert list(result["validation"]) == ["log_loss", "auc"]
    np.testing.assert_array_equal(result["train"]["log_loss"], h.train_loss)
    np.testing.assert_array_equal(result["validation"]["auc"], h.validation_metric)
    best = h.best_iteration
    assert best == model.best_iteration_
    assert best is not None
    assert best + 30 == n - 1
    # The model keeps the trees up to the best iteration: its losses are those.
    kept_train = _log_loss(y, model.predict_proba(X)[:, 1])
    assert h.train_loss[best] == pytest.approx(kept_train, rel=1e-9)
    assert h.validation_loss[best] == pytest.approx(
        _log_loss(yv, model.predict_proba(Xv)[:, 1]), rel=1e-9
    )
    # Training keeps improving after the validation loss stops.
    assert h.train_loss[-1] < h.train_loss[best] < h.train_loss[0]
    assert h.metadata["subtitle"] == "BoostClassifier"
    assert "best_iteration" in repr(h)


def test_regressors_rankers_and_probabilistic_regression():
    rng = np.random.default_rng(1)
    X = rng.random((600, 3))
    y = 3 * X[:, 0] + rng.normal(0, 0.2, 600)
    alone = bamboo_forest.BoostRegressor(n_estimators=40).fit(X, y).training_history_
    assert alone.loss == "rmse"
    assert alone.validation_loss is None
    assert alone.validation_metric is None
    assert alone.metric is None
    assert alone.best_iteration is None
    assert len(alone.train_loss) == 40
    assert list(alone.to_dict()) == ["train"]
    assert np.all(np.diff(alone.train_loss) <= 1e-12)
    # The default eval metric is the loss.
    split = bamboo_forest.BoostRegressor(n_estimators=30).fit(
        X[:400], y[:400], eval_set=(X[400:], y[400:])
    )
    h = split.training_history_
    assert h.metric == "rmse"
    np.testing.assert_array_equal(h.validation_loss, h.validation_metric)
    # The eval metric is the loss: one validation entry.
    assert list(split.evals_result_["validation"]) == ["rmse"]
    old = TrainingHistory._from_summary({"eval_history": [0.5, None]}, "BoostRegressor")
    assert list(old.to_dict()) == ["validation"]
    np.testing.assert_array_equal(old.to_dict()["validation"]["eval_metric"], [0.5, np.nan])

    g = np.repeat(np.arange(30), 20)
    relevance = np.clip(np.floor(X[:, 0] * 4), 0, 3)
    ranker = bamboo_forest.BoostRanker(n_estimators=10).fit(X, relevance, g)
    r = ranker.training_history_
    assert r.loss == "ndcg"
    assert r.loss_higher_is_better
    assert r.train_loss[-1] > r.train_loss[0]

    prob = bamboo_forest.ProbabilisticRegressor(n_estimators=30).fit(
        X[:400], y[:400], eval_set=(X[400:], y[400:])
    )
    p = prob.training_history_
    assert (p.loss, p.metric) == ("nll", "nll")
    result = prob.evals_result_
    assert list(result["validation"]) == ["nll"]
    assert len(p.train_loss) == len(result["validation"]["nll"]) > 0
    np.testing.assert_array_equal(p.validation_metric, result["validation"]["nll"])
    assert np.all(np.diff(p.train_loss) <= 1e-12)


def test_the_history_is_saved_with_the_model(binary, tmp_path):
    X, y, Xv, yv = binary
    model = bamboo_forest.BoostClassifier(n_estimators=20).fit(X, y, eval_set=(Xv, yv))
    model.save(tmp_path / "m.bf")
    loaded: list[Any] = [bamboo_forest.load(tmp_path / "m.bf"), pickle.loads(pickle.dumps(model))]
    for back in loaded:
        h, b = model.training_history_, back.training_history_
        np.testing.assert_array_equal(h.train_loss, b.train_loss)
        assert h.validation_loss is not None
        assert b.validation_loss is not None
        np.testing.assert_array_equal(h.validation_loss, b.validation_loss)
        assert (h.loss, h.metric) == (b.loss, b.metric)


def _never(info: bamboo_forest.StopInfo) -> int | None:
    return None


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(3)
    X = rng.random((3000, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.6 * rng.random(3000) > 1.0).astype(int)
    return X[:2000], y[:2000], X[2000:], y[2000:]


def test_several_eval_metrics_and_stopping_rules(noisy):
    X, y, Xv, yv = noisy

    def fit(rule: str, metric: Any = ("log_loss", "auc")) -> Any:
        return bamboo_forest.BoostClassifier(
            n_estimators=800,
            learning_rate=0.1,
            early_stopping_rounds=30,
            eval_metric=list(metric) if not isinstance(metric, str) else metric,
            early_stopping_rule=rule,
        ).fit(X, y, eval_set=(Xv, yv))

    first, any_, all_ = fit("first"), fit("any"), fit("all")
    alone = fit("first", "log_loss")
    h = first.training_history_
    assert h.metrics == ("log_loss", "auc")
    assert h.metrics_higher_is_better == (False, True)
    assert (h.metric, h.metric_higher_is_better) == ("log_loss", False)
    # Recording a second metric does not change the "first" rule's model.
    np.testing.assert_array_equal(first.predict_proba(Xv), alone.predict_proba(Xv))
    np.testing.assert_array_equal(h.validation_metric, h.validation_loss)
    assert list(first.evals_result_["validation"]) == ["log_loss", "auc"]
    lengths = [m.training_history_.n_iterations for m in (any_, first, all_)]
    assert lengths[0] <= lengths[1] <= lengths[2]
    assert lengths[0] < lengths[2]
    for m in (any_, first, all_):
        hist = m.training_history_
        best = hist.best_iteration
        assert m.n_trees_ == best + 1
        # The first metric's best so far.
        assert hist.validation_loss[best] == hist.validation_loss[: best + 1].min()
    with pytest.raises(ValueError, match="early_stopping_rule"):
        fit("most")


def test_metric_parameters_and_tolerances():
    rng = np.random.default_rng(4)
    X = rng.random((1200, 3))
    y = X[:, 0] + rng.normal(0, 0.1, 1200)
    model = bamboo_forest.BoostRegressor(
        loss="quantile",
        alpha=0.9,
        n_estimators=200,
        early_stopping_rounds=20,
        eval_metric=["pinball", "mae", "pinball:0.5"],
        tolerance=[1e-4, 1e-3, 0.0],
    ).fit(X[:800], y[:800], eval_set=(X[800:], y[800:]))
    h = model.training_history_
    assert h.loss == "pinball:0.9"
    assert h.metrics == ("pinball:0.9", "mae", "pinball:0.5")
    # The median pinball loss is half the absolute error.
    np.testing.assert_allclose(h.validation_metrics["pinball:0.5"], h.validation_metrics["mae"] / 2)
    cases: list[tuple[dict[str, Any], str]] = [
        ({"eval_metric": "pinball"}, "needs its parameter"),
        ({"eval_metric": "pinball:1.5"}, r"in \(0, 1\)"),
        ({"eval_metric": ["mae", "mae"]}, "twice"),
        ({"eval_metric": ["mae", "rmse"], "tolerance": [0.1, 0.2, 0.3]}, "3 values for 2"),
        ({"tolerance": -1.0}, ">= 0"),
    ]
    for bad, message in cases:
        with pytest.raises(ValueError, match=message):
            bamboo_forest.BoostRegressor(n_estimators=5, **bad).fit(
                X[:800], y[:800], eval_set=(X[800:], y[800:])
            )


def test_an_early_stopping_function(noisy):
    X, y, Xv, yv = noisy
    seen: list[bamboo_forest.StopInfo] = []

    def overfit(info: bamboo_forest.StopInfo) -> int | None:
        seen.append(info)
        gap = info.validation["log_loss"] - info.train["log_loss"]
        return info.best_iteration if gap > 0.05 else None

    model = bamboo_forest.BoostClassifier(
        n_estimators=800, learning_rate=0.3, eval_metric="auc", early_stopping=overfit
    ).fit(X, y, eval_set=(Xv, yv))
    h = model.training_history_
    last = seen[-1]
    assert len(seen) == h.n_iterations < 800
    assert last.iteration == h.n_iterations - 1
    assert last.validation["log_loss"] - last.train["log_loss"] > 0.05
    assert h.best_iteration == last.best_iteration == model.n_trees_ - 1
    assert h.validation_metric is not None
    assert np.argmax(h.validation_metric[: last.iteration + 1]) == h.best_iteration
    assert set(last.train) == {"log_loss"}
    assert set(last.validation) == {"log_loss", "auc"}
    np.testing.assert_array_equal(last.history["train"]["log_loss"], h.train_loss)
    np.testing.assert_array_equal(last.history["validation"]["auc"], h.validation_metric)
    # Without validation data, with a ranker, with probabilistic regression.
    calls: list[int] = []

    def at_ten(info: bamboo_forest.StopInfo) -> int | None:
        calls.append(info.iteration)
        assert info.validation == {}
        assert info.best_iteration is None
        return 7 if info.iteration == 10 else None

    reg = bamboo_forest.BoostRegressor(n_estimators=50, early_stopping=at_ten).fit(X, X[:, 0])
    assert (reg.n_trees_, reg.best_iteration_, calls) == (8, 7, list(range(11)))
    g = np.repeat(np.arange(100), 20)
    ranker = bamboo_forest.BoostRanker(
        n_estimators=30, early_stopping=lambda i: 4 if i.iteration == 4 else None
    ).fit(X, np.floor(X[:, 0] * 4), g)
    assert ranker.n_trees_ == 5
    prob = bamboo_forest.ProbabilisticRegressor(
        n_estimators=200, early_stopping=lambda i: i.iteration if i.iteration == 9 else None
    ).fit(X, X[:, 0])
    assert prob.training_history_.n_iterations == 10
    assert prob.training_history_.best_iteration == 9

    # The function's own exceptions reach the caller.
    def broken(info: bamboo_forest.StopInfo) -> int | None:
        if info.iteration == 2:
            raise KeyError("in the rule")
        return None

    with pytest.raises(KeyError, match="in the rule"):
        bamboo_forest.BoostRegressor(n_estimators=10, early_stopping=broken).fit(X, X[:, 0])
    for out, error in [(True, TypeError), (1.0, TypeError), (3, ValueError)]:
        rule: Any = lambda i, out=out: out if i.iteration == 2 else None  # noqa: E731
        with pytest.raises(error):
            bamboo_forest.BoostRegressor(n_estimators=10, early_stopping=rule).fit(X, X[:, 0])
    with pytest.raises(TypeError, match="callable"):
        bamboo_forest.BoostRegressor(n_estimators=10, early_stopping=5).fit(X, X[:, 0])  # ty: ignore[invalid-argument-type]
    # A parameter like any other; save does not store it, pickling keeps it.
    params = bamboo_forest.BoostClassifier(early_stopping=overfit).get_params()
    assert params["early_stopping"] is overfit
    loaded: Any = bamboo_forest.BambooForestEstimator.from_bytes(model.to_bytes())
    assert loaded.early_stopping is None
    kept = bamboo_forest.BoostRegressor(n_estimators=3, early_stopping=_never).fit(X, X[:, 0])
    assert pickle.loads(pickle.dumps(kept)).early_stopping is _never
