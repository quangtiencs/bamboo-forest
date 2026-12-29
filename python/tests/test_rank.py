"""BoostRanker, ranking metrics and distributed ranking."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from bamboo_forest import BoostRanker, BoostRegressor, ranking_score
from bamboo_forest.distributed import fit_in_threads, group_keys, prepare

LOSSES = ["yetirank", "lambdarank", "pairwise", "xendcg", "query_rmse", "query_softmax"]


def _ltr(groups: int, seed: int, size: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Relevance 0..4 driven by x0 + x1 x2; a per-group shift on x4."""
    rng = np.random.default_rng(seed)
    n = groups * size
    X = rng.normal(size=(n, 5))
    g = np.repeat(np.arange(groups) * 7 + 3, size)
    X[:, 4] += np.repeat(rng.normal(size=groups), size)
    s = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=n)
    y = np.clip(np.floor(s + 1.5), 0, 4)
    return X, y, g


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, ...]:
    X, y, g = _ltr(250, 0)
    Xt, yt, gt = _ltr(80, 1)
    return X, y, g, Xt, yt, gt


@pytest.mark.parametrize("loss", LOSSES)
def test_every_loss_ranks_close_to_the_oracle(data, loss):
    X, y, g, Xt, yt, gt = data
    oracle = ranking_score(yt, Xt[:, 0] + 0.5 * Xt[:, 1] * Xt[:, 2], gt)
    constant = ranking_score(yt, np.zeros(len(yt)), gt)
    model = BoostRanker(loss, n_estimators=150).fit(X, y, g, eval_set=(Xt, yt, gt))
    score = model.score(Xt, yt, gt)
    assert score > constant + 0.8 * (oracle - constant), (score, constant, oracle)
    assert [len(v) for v in model.evals_result_["validation"].values()] == [150]
    assert model.predict(Xt).shape == (len(yt),)


def test_rows_of_a_group_need_not_be_contiguous(data):
    X, y, g = data[:3]
    perm = np.random.default_rng(3).permutation(len(y))
    # Pairwise gradients do not depend on the order of tied scores (LambdaMART's
    # first ranking does): shuffled rows give the same model up to the
    # floating-point order of the sums.
    kw: dict[str, Any] = {"loss": "pairwise", "n_estimators": 30, "subsample": 1.0}
    a = BoostRanker(**kw).fit(X, y, g)
    b = BoostRanker(**kw).fit(X[perm], y[perm], g[perm])
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-9)


def test_group_ids_and_column_names(data):
    pd = pytest.importorskip("pandas")
    X, y, g = data[:3]
    kw: dict[str, Any] = {"n_estimators": 20}
    ref = BoostRanker(**kw).fit(X, y, g)
    as_text = BoostRanker(**kw).fit(X, y, np.char.add("q", g.astype(str)))
    np.testing.assert_array_equal(ref.predict(X), as_text.predict(X))
    df = pd.DataFrame({f"f{i}": X[:, i] for i in range(5)})
    df["rel"], df["qid"] = y, g
    named = BoostRanker(**kw).fit(df, "rel", "qid")
    assert list(named.feature_names_in_) == [f"f{i}" for i in range(5)]
    np.testing.assert_array_equal(named.predict(df.drop(columns=["rel", "qid"])), ref.predict(X))


def test_group_weights(data):
    X, y, g = data[:3]
    w = 1.0 + (g % 3)
    model = BoostRanker(n_estimators=10).fit(X, y, g, sample_weight=w)
    plain = BoostRanker(n_estimators=10).fit(X, y, g)
    assert not np.array_equal(model.predict(X), plain.predict(X))
    with pytest.raises(ValueError, match="per group"):
        BoostRanker(n_estimators=5).fit(X, y, g, sample_weight=np.arange(len(y)) + 1.0)


def test_validation_fraction_holds_out_whole_groups(data):
    X, y, g = data[:3]
    model = BoostRanker(
        n_estimators=1000, learning_rate=0.3, validation_fraction=0.2, early_stopping_rounds=10
    ).fit(X, y, g)
    assert model.best_iteration_ is not None
    assert model.n_trees_ == model.best_iteration_ + 1 < 1000
    tr, val = BoostRanker._split_groups(g, 0.2, 0)
    assert not set(g[tr]) & set(g[val])
    assert len(set(g[val])) == 50


def test_auto_number_of_trees(data):
    X, y, g, Xt, yt, gt = data
    model = BoostRanker(n_estimators="auto", learning_rate=0.3, early_stopping_rounds=10)
    model.fit(X, y, g)
    assert model.best_iteration_ is None
    assert 1 <= model.n_trees_ < 1000
    assert ranking_score(yt, model.predict(Xt), gt) > 0.8


def test_parameters_and_errors(data):
    X, y, g = data[:3]
    with pytest.raises(ValueError, match="unknown ranking loss"):
        BoostRanker("squared_error").fit(X, y, g)
    with pytest.raises(ValueError, match="rank_top_k"):
        BoostRanker("lambdarank", rank_top_k=5, rank_pairs_per_sample=2).fit(X, y, g)
    with pytest.raises(ValueError, match="labels >= 0"):
        BoostRanker("lambdarank").fit(X, y - 1, g)
    with pytest.raises(ValueError, match="ranking metrics"):
        BoostRanker(eval_metric="rmse").fit(X, y, g, eval_set=(X, y, g))
    with pytest.raises(ValueError, match="ranking loss"):
        BoostRegressor(eval_metric="ndcg@5").fit(X, y, eval_set=(X, y))
    variants: list[tuple[str, dict[str, Any]]] = [
        ("lambdarank", {"rank_metric": "map", "rank_top_k": 10}),
        ("lambdarank", {"rank_pairs_per_sample": 3, "rank_exp_gain": False}),
        ("yetirank", {"rank_metric": "ndcg", "rank_neighbors": 2, "rank_top_k": 10}),
        ("pairwise", {"rank_sigma": 2.0}),
    ]
    for loss, extra in variants:
        m = BoostRanker(loss, n_estimators=20, eval_metric="map@5", **extra)
        m.fit(X, y, g, eval_set=(X, y, g))
        assert 0.5 < m.evals_result_["validation"]["map@5"][-1] <= 1.0


def test_missing_group_ids_are_rejected(data):
    X, y, g = data[:3]
    gf = g.astype(float)
    gf[5] = np.nan
    go = g.astype(str).astype(object)
    go[5] = None
    for bad in (gf, go):
        with pytest.raises(ValueError, match="missing values"):
            BoostRanker(n_estimators=2).fit(X, y, bad)
        with pytest.raises(ValueError, match="missing values"):
            BoostRanker(n_estimators=2).fit(X, y, g, eval_set=(X, y, bad))
        with pytest.raises(ValueError, match="missing values"):
            ranking_score(y, y, bad, "ndcg@5")
        with pytest.raises(ValueError, match="missing values"):
            group_keys(bad)
    pd = pytest.importorskip("pandas")
    for bad in (
        pd.Series(g, dtype="Int64").mask(np.arange(len(g)) == 5),
        pd.Series(g.astype(str), dtype="string").mask(np.arange(len(g)) == 5),
    ):
        with pytest.raises(ValueError, match="missing values"):
            BoostRanker(n_estimators=2).fit(X, y, bad)
        with pytest.raises(ValueError, match="missing values"):
            group_keys(bad)


def test_group_keys_do_not_depend_on_other_rows(data):
    # Integer ids keep their key whatever else a worker's partition holds.
    g = data[2]
    np.testing.assert_array_equal(group_keys(g.astype(float)), group_keys(g))
    np.testing.assert_array_equal(group_keys(g[:3].astype(float)), group_keys(g)[:3])


def test_persistence_and_cloning(data):
    X, y, g, Xt = data[:4]
    model = BoostRanker(n_estimators=20, rank_top_k=7).fit(X, y, g)
    again = BoostRanker.from_bytes(model.to_bytes())
    assert isinstance(again, BoostRanker)
    np.testing.assert_array_equal(again.predict(Xt), model.predict(Xt))
    assert again.get_params() == model.get_params()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(Xt), model.predict(Xt))
    sklearn_base = pytest.importorskip("sklearn.base")
    assert sklearn_base.clone(model).get_params() == model.get_params()


def test_onnx_export_matches_scores(data):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    X, y, g, Xt = data[:4]
    model = BoostRanker(n_estimators=20).fit(X, y, g)
    sess = ort.InferenceSession(model.to_onnx(), providers=["CPUExecutionProvider"])
    out = np.asarray(sess.run(["prediction"], {"X": np.ascontiguousarray(Xt)})[0])[:, 0]
    np.testing.assert_allclose(out, model.predict(Xt), rtol=1e-12, atol=1e-12)


def test_ranking_score_matches_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(5)
    y = rng.integers(0, 4, size=(30, 8)).astype(float)
    s = rng.normal(size=(30, 8))
    g = np.repeat(np.arange(30), 8)
    for k in (3, 8):
        want = metrics.ndcg_score(y, s, k=k)
        got = ranking_score(y.ravel(), s.ravel(), g, f"ndcg_linear@{k}")
        assert abs(got - want) < 1e-12
    # MRR, precision and AUC by hand.
    yb = (y > 1).astype(float)
    first = np.array(
        [np.flatnonzero(yb[i][np.argsort(-s[i])])[:1] for i in range(30)], dtype=object
    )
    mrr = np.mean([1.0 / (f[0] + 1) if len(f) else 0.0 for f in first])
    assert abs(ranking_score(yb.ravel(), s.ravel(), g, "mrr") - mrr) < 1e-12
    prec = np.mean([yb[i][np.argsort(-s[i])][:3].mean() for i in range(30)])
    assert abs(ranking_score(yb.ravel(), s.ravel(), g, "precision@3") - prec) < 1e-12
    aucs = [metrics.roc_auc_score(yb[i], s[i]) for i in range(30) if 0 < yb[i].sum() < 8]
    assert abs(ranking_score(yb.ravel(), s.ravel(), g, "query_auc") - np.mean(aucs)) < 1e-12
    with pytest.raises(ValueError, match="not a ranking metric"):
        ranking_score(y.ravel(), s.ravel(), g, "rmse")


def test_distributed_ranking_matches_the_standalone_fit(data):
    X, y, g, Xt, yt, gt = data
    kw: dict[str, Any] = {"n_estimators": 25, "subsample": 1.0}
    est = BoostRanker(**kw)
    job = prepare(est, X, y, n_rows=len(y), eval_set=(Xt, yt, gt))
    cut = 2000  # a group boundary (groups of 20 rows)
    parts = [
        (X[:cut], y[:cut], None, 0, g[:cut]),
        (X[cut:], y[cut:], None, cut, g[cut:]),
    ]
    model: Any = fit_in_threads(job, parts)
    ref = BoostRanker(**kw).fit(X, y, g, eval_set=(Xt, yt, gt))
    np.testing.assert_allclose(model.predict(Xt), ref.predict(Xt), atol=1e-9)
    for part, curves in ref.evals_result_.items():
        for name, values in curves.items():
            np.testing.assert_allclose(model.evals_result_[part][name], values, atol=1e-12)
    split = [
        (X[: cut + 5], y[: cut + 5], None, 0, g[: cut + 5]),
        (X[cut + 5 :], y[cut + 5 :], None, cut + 5, g[cut + 5 :]),
    ]
    with pytest.raises(ValueError, match="same worker"):
        fit_in_threads(job, split)
    with pytest.raises(ValueError, match="needs chunks"):
        fit_in_threads(job, [(X, y, None)])


def test_dask_ranking_moves_partitions_that_share_a_group(data):
    distributed = pytest.importorskip("distributed")
    dd = pytest.importorskip("dask.dataframe")
    pd = pytest.importorskip("pandas")
    from bamboo_forest import dask as bf_dask

    X, y, g = data[:3]
    df = pd.DataFrame({f"f{i}": X[:, i] for i in range(5)})
    df["rel"], df["qid"] = y, g
    # 7 partitions of uneven sizes: groups straddle partition boundaries.
    ddf = dd.from_pandas(df, npartitions=7, sort=False)
    kw: dict[str, Any] = {"loss": "lambdarank", "n_estimators": 20, "subsample": 1.0}
    with (
        distributed.LocalCluster(
            n_workers=3, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        model: Any = bf_dask.fit(BoostRanker(**kw), ddf, "rel", group="qid", client=client)
    features = df.drop(columns=["rel", "qid"])
    ref = BoostRanker(**kw).fit(features, y, g)
    np.testing.assert_allclose(model.predict(features), ref.predict(features), atol=1e-9)


def test_ray_ranking_keeps_groups_on_one_task(data):
    ray = pytest.importorskip("ray")
    pytest.importorskip("ray.data")
    pd = pytest.importorskip("pandas")
    from bamboo_forest import ray as bf_ray

    X, y, g = data[:3]
    df = pd.DataFrame({f"f{i}": X[:, i] for i in range(5)})
    df["rel"], df["qid"] = y, g
    kw: dict[str, Any] = {"loss": "yetirank", "n_estimators": 20, "subsample": 1.0}
    ray.init(num_cpus=4, include_dashboard=False, log_to_driver=False, configure_logging=False)
    try:
        ctx = ray.data.DataContext.get_current()
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        ds = ray.data.from_pandas(df).repartition(6)
        model: Any = bf_ray.fit(
            BoostRanker(**kw),
            ds,
            label_col="rel",
            group_col="qid",
            num_workers=2,
            cpus_per_worker=1,
            timeout=120,
        )
    finally:
        ray.shutdown()
    features = df.drop(columns=["rel", "qid"])
    ref = BoostRanker(**kw).fit(features, y, g)
    np.testing.assert_allclose(model.predict(features), ref.predict(features), atol=1e-9)
