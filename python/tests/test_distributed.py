"""Distributed fits (bamboo_forest.distributed): workers as threads over TCP."""

from __future__ import annotations

import pickle
import threading
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from bamboo_forest import (
    BoostClassifier,
    BoostRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from bamboo_forest.distributed import (
    Rendezvous,
    exchange_with,
    fit_in_threads,
    parse_bytes,
    prepare,
)

pd = pytest.importorskip("pandas")


def _data(n: int = 900, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[rng.random(n) < 0.05, 2] = np.nan
    y_reg = X[:, 0] - 2 * np.nan_to_num(X[:, 2]) + 0.3 * rng.normal(size=n)
    y_cls = np.digitize(X[:, 0] + X[:, 1], [-0.7, 0.7])
    return X, y_reg, y_cls


def _parts(X, y, world, w=None):
    bounds = np.linspace(0, len(X), world + 1).astype(int)
    return [(X[a:b], y[a:b], None if w is None else w[a:b]) for a, b in pairwise(bounds)]


def _fit(est, X, y, world, w=None, **kw) -> Any:
    job = prepare(est, X, y, n_rows=len(X), **kw)
    job = pickle.loads(pickle.dumps(job))
    return fit_in_threads(job, _parts(X, y, world, w))


@pytest.mark.parametrize("world", [1, 3])
def test_forest_without_row_sampling_matches_standalone(world):
    X, y_reg, y_cls = _data()
    kw: dict[str, Any] = {
        "n_estimators": 8,
        "bootstrap": False,
        "min_samples_leaf": 20,
        "max_depth": 8,
    }
    clf = _fit(RandomForestClassifier(**kw), X, y_cls, world)
    # A distributed fit grows adaptive leaves unless honest=True is asked for
    # (then it raises); the standalone classifier is honest by default.
    ref = RandomForestClassifier(**kw, honest=False).fit(X, y_cls)
    np.testing.assert_allclose(clf.predict_proba(X), ref.predict_proba(X), atol=1e-9)
    assert clf.classes_.tolist() == ref.classes_.tolist()
    y2 = np.column_stack([y_reg, -y_reg])
    reg = _fit(RandomForestRegressor(**kw), X, y2, world)
    ref = RandomForestRegressor(**kw).fit(X, y2)
    np.testing.assert_allclose(reg.predict(X), ref.predict(X), atol=1e-9)


@pytest.mark.parametrize("world", [1, 4])
def test_boosting_matches_standalone(world):
    X, y_reg, y_cls = _data()
    kw: dict[str, Any] = {"n_estimators": 30, "subsample": 1.0}
    reg = _fit(BoostRegressor(**kw), X, y_reg, world)
    ref = BoostRegressor(**kw).fit(X, y_reg)
    np.testing.assert_allclose(reg.predict(X), ref.predict(X), atol=1e-7)
    clf = _fit(BoostClassifier(growth="depthwise", **kw), X, y_cls, world)
    ref = BoostClassifier(growth="depthwise", **kw).fit(X, y_cls)
    np.testing.assert_allclose(clf.predict_proba(X), ref.predict_proba(X), atol=1e-7)


def test_sampled_fits_do_not_depend_on_the_number_of_workers():
    X, y_reg, y_cls = _data()
    one = _fit(BoostRegressor(n_estimators=20, sampling="mvs"), X, y_reg, 1)
    many = _fit(BoostRegressor(n_estimators=20, sampling="mvs"), X, y_reg, 3)
    np.testing.assert_allclose(one.predict(X), many.predict(X), atol=1e-7)
    kw: dict[str, Any] = {"n_estimators": 10, "oob_score": True, "min_samples_leaf": 10}
    one = _fit(RandomForestClassifier(**kw), X, y_cls, 1)
    many = _fit(RandomForestClassifier(**kw), X, y_cls, 4)
    np.testing.assert_allclose(one.predict_proba(X), many.predict_proba(X), atol=1e-9)
    assert one.oob_score_ == pytest.approx(many.oob_score_, abs=1e-12)


def test_weights_eval_set_and_early_stopping_match_standalone():
    X, y_reg, _ = _data(1200, 3)
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=len(X))
    Xt, yt, wt, Xv, yv = X[:900], y_reg[:900], w[:900], X[900:], y_reg[900:]
    kw: dict[str, Any] = {"n_estimators": 300, "subsample": 1.0, "early_stopping_rounds": 5}
    job = prepare(BoostRegressor(**kw), Xt, yt, n_rows=900, eval_set=(Xv, yv))
    model: Any = fit_in_threads(job, _parts(Xt, yt, 3, wt))
    ref = BoostRegressor(**kw).fit(Xt, yt, sample_weight=wt, eval_set=(Xv, yv))
    assert model.best_iteration_ == ref.best_iteration_
    np.testing.assert_allclose(model.predict(Xv), ref.predict(Xv), atol=1e-7)


_stop_calls: list[int] = []


def _stop_on_the_tenth_call(info: Any) -> int | None:
    # A rule with state: run on every worker, the workers would disagree.
    _stop_calls.append(info.iteration)
    return info.iteration - 2 if len(_stop_calls) == 10 else None


def test_an_early_stopping_function_runs_on_the_first_worker():
    X, y_reg, _ = _data(1200, 5)
    Xt, yt, Xv, yv = X[:900], y_reg[:900], X[900:], y_reg[900:]
    kw: dict[str, Any] = {
        "n_estimators": 100,
        "subsample": 1.0,
        "eval_metric": ["rmse", "mae"],
        "early_stopping": _stop_on_the_tenth_call,
    }
    _stop_calls.clear()
    job = prepare(BoostRegressor(**kw), Xt, yt, n_rows=900, eval_set=(Xv, yv))
    job = pickle.loads(pickle.dumps(job))
    model: Any = fit_in_threads(job, _parts(Xt, yt, 3))
    assert _stop_calls == list(range(10))
    assert (model.n_trees_, model.best_iteration_) == (8, 7)
    assert model.training_history_.metrics == ("rmse", "mae")
    assert model.early_stopping is _stop_on_the_tenth_call


def test_dataframes_with_integer_coded_categories():
    rng = np.random.default_rng(4)
    n = 800
    df = pd.DataFrame({"a": rng.normal(size=n), "c": rng.integers(0, 6, size=n)})
    y = df["a"] + (df["c"] % 3) + 0.1 * rng.normal(size=n)
    kw: dict[str, Any] = {"n_estimators": 20, "subsample": 1.0, "categorical_features": ["c"]}
    # The sample holds codes 0..3 only: the cardinality over every worker is given.
    sample = df[df["c"] < 4]
    job = prepare(BoostRegressor(**kw), sample, y[sample.index], n_rows=n, cardinalities={"c": 6})
    parts = [(df.iloc[:400], y[:400], None), (df.iloc[400:], y[400:], None)]
    model: Any = fit_in_threads(job, parts)
    assert model.feature_names_in_.tolist() == ["a", "c"]
    assert np.corrcoef(model.predict(df), y)[0, 1] > 0.95
    # Without it, a worker meeting code 5 stops every worker with the same message.
    job = prepare(BoostRegressor(**kw), sample, y[sample.index], n_rows=n)
    with pytest.raises((ValueError, RuntimeError), match="cardinalities"):
        fit_in_threads(job, parts)


def test_unsupported_features_are_named():
    X, y_reg, _ = _data(200)
    with pytest.raises(NotImplementedError, match="IsolationForest"):
        prepare(IsolationForest(), X, None, n_rows=200)
    with pytest.raises(NotImplementedError, match="validation_fraction"):
        prepare(BoostRegressor(validation_fraction=0.2), X, y_reg, n_rows=200)
    with pytest.raises(NotImplementedError, match="boosting_type"):
        prepare(BoostRegressor(boosting_type="ordered"), X, y_reg, n_rows=200)
    df = pd.DataFrame({"a": X[:, 0], "s": np.where(X[:, 1] > 0, "x", "y")})
    with pytest.raises(NotImplementedError, match="integer codes"):
        prepare(BoostRegressor(), df, y_reg, n_rows=200)


def test_a_bad_worker_fails_every_worker_with_its_message():
    X, _, y_cls = _data(600)
    job = prepare(RandomForestClassifier(n_estimators=4), X, y_cls, n_rows=600, classes=[0, 1, 2])
    parts = _parts(X, y_cls, 3)
    parts[2] = (parts[2][0], np.full(len(parts[2][1]), 7), None)
    with pytest.raises(ValueError, match=r"worker 2 failed before training: y: label 7"):
        fit_in_threads(job, parts)
    with pytest.raises(ValueError, match="not in classes"):
        prepare(RandomForestClassifier(), X, y_cls, n_rows=600, classes=[0, 1])


def test_memory_limit():
    X, y_reg, _ = _data(600)
    job = prepare(RandomForestRegressor(n_estimators=4), X, y_reg, n_rows=600, memory_limit="1k")
    with pytest.raises(ValueError, match="memory_limit"):
        fit_in_threads(job, _parts(X, y_reg, 2))
    job = prepare(RandomForestRegressor(n_estimators=4), X, y_reg, n_rows=600, memory_limit="1g")
    assert fit_in_threads(job, _parts(X, y_reg, 2)).n_trees_ == 4


def test_parse_bytes():
    assert parse_bytes(None) is None
    assert parse_bytes(1024) == 1024
    assert parse_bytes("4g") == 4 << 30
    assert parse_bytes("512MiB") == 512 << 20
    assert parse_bytes("1.5k") == 1536
    for bad in ("lots", "-1g", 0):
        with pytest.raises(ValueError, match="memory"):
            parse_bytes(bad)


def test_the_fitted_model_saves_and_loads():
    X, y_reg, _ = _data(400)
    model = _fit(BoostRegressor(n_estimators=5), X, y_reg, 2)
    again = type(model).from_bytes(model.to_bytes())
    np.testing.assert_array_equal(again.predict(X), model.predict(X))
    assert model.get_params() == BoostRegressor(n_estimators=5).get_params()


def test_rendezvous_gathers_by_rank_and_refuses_strangers():
    with Rendezvous(3, "127.0.0.1", timeout=20) as rdv:
        # A wrong token is dropped: that client sees the connection close.
        with pytest.raises(ConnectionError):
            exchange_with(rdv.address, "not-the-token", 0, "intruder", timeout=5)
        out: dict[int, list[str]] = {}

        def run(rank: int) -> None:
            out[rank] = exchange_with(rdv.address, rdv.token, rank, f"v{rank}", timeout=20)

        threads = [threading.Thread(target=run, args=(r,)) for r in (2, 0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert out == {r: ["v0", "v1", "v2"] for r in range(3)}


def test_rendezvous_times_out_when_a_worker_is_missing():
    with Rendezvous(2, "127.0.0.1", timeout=1) as rdv:
        with pytest.raises(ConnectionError, match="closed before every worker"):
            exchange_with(rdv.address, rdv.token, 0, "alone", timeout=5)
        assert rdv.error is not None
        assert "1 of 2" in rdv.error
