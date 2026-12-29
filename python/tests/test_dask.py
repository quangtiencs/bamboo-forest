"""bamboo_forest.dask on a local Dask cluster (skipped without dask.distributed)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from bamboo_forest import (
    BoostRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

distributed = pytest.importorskip("distributed")
dd = pytest.importorskip("dask.dataframe")
da = pytest.importorskip("dask.array")
pd = pytest.importorskip("pandas")

from bamboo_forest import dask as bf_dask  # noqa: E402


@pytest.fixture(scope="module")
def client() -> Any:
    with (
        distributed.LocalCluster(
            n_workers=3, threads_per_worker=2, processes=True, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster) as c,
    ):
        yield c


def _frame(n: int = 1200, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X[rng.random(n) < 0.05, 1] = np.nan
    code = rng.integers(0, 5, size=n)
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "code": code})
    df["y"] = X[:, 0] - np.nan_to_num(X[:, 1]) + (code == 3) + 0.2 * rng.normal(size=n)
    df["label"] = np.where(df["y"] > 0.5, "high", "low")
    df["w"] = rng.uniform(0.5, 2.0, size=n)
    return df


def test_dataframe_boosting_matches_standalone(client):
    pdf = _frame()
    features = ["a", "b", "c", "code"]
    ddf = dd.from_pandas(pdf, npartitions=6)
    kw: dict[str, Any] = {"n_estimators": 30, "subsample": 1.0, "categorical_features": ["code"]}
    model: Any = bf_dask.fit(
        BoostRegressor(**kw), ddf[features], ddf["y"], sample_weight=ddf["w"], client=client
    )
    ref = BoostRegressor(**kw).fit(pdf[features], pdf["y"], sample_weight=pdf["w"])
    np.testing.assert_allclose(model.predict(pdf[features]), ref.predict(pdf[features]), atol=1e-7)
    assert model.n_jobs == -1
    pred = bf_dask.predict(model, ddf[features]).compute()
    np.testing.assert_allclose(pred, model.predict(pdf[features]), atol=1e-12)


def test_array_forest_matches_standalone(client):
    pdf = _frame(seed=1)
    X = pdf[["a", "b", "c"]].to_numpy()
    y = pdf["label"].to_numpy()
    dX = da.from_array(X, chunks=(250, 2))  # columns split: rechunked
    dy = da.from_array(y, chunks=250)
    kw: dict[str, Any] = {"n_estimators": 8, "bootstrap": False, "min_samples_leaf": 20}
    model: Any = bf_dask.fit(RandomForestClassifier(**kw), dX, dy, client=client)
    # Distributed fits grow adaptive leaves; standalone classifiers are honest.
    ref = RandomForestClassifier(**kw, honest=False).fit(X, y)
    assert model.classes_.tolist() == ["high", "low"]
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), atol=1e-9)
    proba = bf_dask.predict(model, dX, method="predict_proba").compute()
    np.testing.assert_allclose(proba, model.predict_proba(X))
    labels = bf_dask.predict(model, dX).compute()
    assert labels.tolist() == model.predict(X).tolist()


def test_column_names_eval_set_and_early_stopping(client):
    pdf = _frame(seed=2)
    train, valid = pdf.iloc[:900], pdf.iloc[900:]
    features = ["a", "b", "c"]
    ddf = dd.from_pandas(train[[*features, "y"]], npartitions=4)
    kw: dict[str, Any] = {"n_estimators": 400, "subsample": 1.0, "early_stopping_rounds": 5}
    ev = (dd.from_pandas(valid[features], npartitions=2), valid["y"])
    model: Any = bf_dask.fit(BoostRegressor(**kw), ddf, "y", eval_set=ev, client=client)
    ref = BoostRegressor(**kw).fit(
        train[features], train["y"], eval_set=(valid[features], valid["y"])
    )
    assert model.best_iteration_ == ref.best_iteration_


def test_sampled_fits_and_errors(client):
    pdf = _frame(seed=3)
    features = ["a", "b", "c"]
    kw: dict[str, Any] = {"n_estimators": 6, "oob_score": True, "min_samples_leaf": 10}
    one: Any = bf_dask.fit(
        RandomForestRegressor(**kw),
        dd.from_pandas(pdf, npartitions=1)[features],
        pdf["y"].pipe(lambda s: dd.from_pandas(s, npartitions=1)),
        client=client,
    )
    ddf = dd.from_pandas(pdf, npartitions=5)
    many: Any = bf_dask.fit(RandomForestRegressor(**kw), ddf[features], ddf["y"], client=client)
    np.testing.assert_allclose(one.predict(pdf[features]), many.predict(pdf[features]), atol=1e-9)
    with pytest.raises(NotImplementedError, match="boosting_type"):
        bf_dask.fit(BoostRegressor(boosting_type="ordered"), ddf[features], ddf["y"], client=client)
    with pytest.raises(ValueError, match="memory_limit"):
        bf_dask.fit(
            RandomForestRegressor(n_estimators=4),
            ddf[features],
            ddf["y"],
            client=client,
            memory_limit="1k",
        )
    bad = dd.from_pandas(pdf.assign(y=np.where(pdf.index == 7, np.nan, pdf["y"])), npartitions=5)
    with pytest.raises(ValueError, match="NaN"):
        bf_dask.fit(BoostRegressor(), bad[features], bad["y"], client=client)
