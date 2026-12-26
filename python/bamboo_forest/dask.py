"""Fit and apply Bamboo Forest models on Dask collections (``dask.distributed``).

:func:`fit` trains any estimator of :data:`bamboo_forest.distributed.SUPPORTED`
on a Dask DataFrame or Array: every Dask worker holding partitions becomes one
worker of the fit and bins its own partitions (no data moves between machines),
then the workers sum their statistics over TCP, so the model is the one a single
machine grows from all the rows (see :mod:`bamboo_forest.distributed`). The
result is an ordinary fitted estimator; :func:`predict` applies it to a Dask
collection.

Dask is imported when these functions run, never by ``import bamboo_forest``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._data import infer_schema, input_kind, n_rows, raw_columns, take_rows
from bamboo_forest.distributed import (
    Rendezvous,
    exchange_with,
    fit_worker,
    group_components,
    group_keys,
    local_host,
    prepare,
)

__all__ = ["fit", "predict"]


def _host_of(address: str) -> str:
    """Host of a Dask worker address such as ``tcp://10.0.0.5:39143``."""
    return urlsplit(address if "://" in address else f"tcp://{address}").hostname or "127.0.0.1"


def _materialize(x: Any) -> Any:
    """Compute a Dask collection (eval sets are small); leave other data as is."""
    return x.compute() if hasattr(x, "dask") and hasattr(x, "compute") else x


def _part_stats(part: tuple[Any, ...], classifier: bool) -> dict[str, Any]:
    """Rows, weight sum, labels, query groups and column maxima of one partition."""
    X, y, w, g = part
    out: dict[str, Any] = {"n": n_rows(X), "w": None if w is None else float(np.sum(w))}
    if g is not None:
        out["groups"] = np.unique(group_keys(g))
    if classifier:
        out["labels"] = np.unique(np.asarray(y)).tolist()
    maxima: dict[str, float] = {}
    for name, col in raw_columns(X):
        arr = np.asarray(col)
        if arr.dtype.kind in "iuf" and arr.size:
            top = np.nanmax(arr) if arr.dtype.kind == "f" else arr.max()
            if np.isfinite(top):
                maxima[name] = float(top)
    out["max"] = maxima
    return out


def _part_sample(part: tuple[Any, ...], k: int, seed: int) -> tuple[Any, Any]:
    X, y = part[0], part[1]
    n = n_rows(X)
    idx = np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))
    return take_rows(X, idx), np.asarray(y)[idx]


def _concat(chunks: list[Any]) -> Any:
    if input_kind(chunks[0]) == "pandas":
        import pandas as pd  # the partitions are pandas: it is installed

        return pd.concat(chunks)
    return np.concatenate([np.asarray(c) for c in chunks])


def _worker_task(
    job: Any,
    rank: int,
    parts: list[tuple[Any, ...]],
    starts: list[int],
    address: str,
    token: str,
) -> bytes:
    from distributed import get_worker

    host = _host_of(get_worker().address)
    return fit_worker(
        job,
        # Rows are numbered by their position in the collection, so the model
        # does not depend on which worker holds which partition.
        (
            (*part[:3], start) if part[3] is None else (*part[:3], start, part[3])
            for part, start in zip(parts, starts, strict=True)
        ),
        rank=rank,
        exchange=lambda s: exchange_with(address, token, rank, s, job.timeout),
        host=host,
    )


def _split(X: Any, y: Any, w: Any, g: Any = None) -> tuple[Any, Any, Any, Any]:
    """Resolve column names of ``X`` given as ``y`` / ``w`` / ``g``."""
    drop = [c for c in (y, w, g) if isinstance(c, str)]
    if drop:
        if not hasattr(X, "columns"):
            raise TypeError("a column name as y, sample_weight or group needs a Dask DataFrame")
        y = X[y] if isinstance(y, str) else y
        w = X[w] if isinstance(w, str) else w
        g = X[g] if isinstance(g, str) else g
        X = X.drop(columns=drop)
    return X, y, w, g


def _blocks(x: Any) -> list[Any]:
    """Delayed row blocks of a Dask DataFrame / Series / Array."""
    parts = x.to_delayed()
    if isinstance(parts, np.ndarray):  # arrays: one block per chunk of rows
        if parts.ndim == 2:
            if parts.shape[1] != 1:
                raise ValueError("internal error: columns of X are not in one chunk")
            parts = parts[:, 0]
        return list(parts.ravel())
    return list(parts)


def fit(
    estimator: BambooForestEstimator,
    X: Any,
    y: Any,
    *,
    sample_weight: Any = None,
    group: Any = None,
    eval_set: tuple[Any, ...] | None = None,
    client: Any = None,
    cardinalities: Mapping[str, int] | None = None,
    sample_rows: int = 200_000,
    memory_limit: int | str | None = None,
    timeout: float = 1800.0,
) -> BambooForestEstimator:
    """Fit ``estimator`` on a Dask collection.

    Parameters
    ----------
    estimator : estimator
        An unfitted :data:`bamboo_forest.distributed.SUPPORTED` estimator (not
        modified). With ``n_jobs=-1`` (the default) every worker uses its Dask
        threads (the fewest of any worker); another value is the threads of every
        worker.
    X : dask.dataframe.DataFrame or dask.array.Array
        Training rows (an array is rechunked to hold every column in one chunk).
    y : dask Series or Array, or str
        Targets, aligned with the partitions of ``X``, or the name of a column of ``X``.
    sample_weight : dask Series or Array, or str, optional
        Sample weights, or the name of a column of ``X``.
    group : dask Series or Array, or str, optional
        Query groups (rankers only, required by them), or the name of a column
        of ``X``. Partitions sharing a group are fitted by the same worker
        (moved there if needed): keep the rows of a group in one partition, or
        in neighbouring ones (sorted by group), so the work stays spread.
    eval_set : tuple, optional
        ``(X_val, y_val)`` or ``(X_val, y_val, sample_weight_val)`` (boosting;
        rankers: ``(X_val, y_val, group_val[, sample_weight_val])``): computed
        on the client and given to every worker; keep it small.
    client : distributed.Client, optional
        Default: the current client.
    cardinalities : mapping, optional
        Cardinality of integer-coded categorical features, by name; default:
        the largest code over every row + 1 (give more to leave room for codes
        absent from the training rows).
    sample_rows : int
        Rows sampled to learn the feature layout and the bins.
    memory_limit : int or str, optional
        Bytes a worker may use for training (e.g. ``"4g"``); default: no limit.
    timeout : float
        Seconds to wait for a connection or for another worker's data.

    Returns
    -------
    estimator
        The fitted estimator (a new object).
    """
    import dask
    from distributed import default_client, wait

    client = client or default_client()
    ranking = getattr(estimator, "_kind", None) == "rank"
    if ranking and group is None:
        raise ValueError(f"{type(estimator).__name__} needs group (the query groups)")
    if not ranking and group is not None:
        raise ValueError("group is only used by rankers")
    X, y, w, g = _split(X, y, sample_weight, group)
    if getattr(X, "ndim", 2) == 2 and hasattr(X, "chunks") and len(X.chunks[1]) > 1:
        X = X.rechunk({1: -1})
    xs, ys = _blocks(X), _blocks(y)
    ws: list[Any] = [None] * len(xs) if w is None else _blocks(w)
    gs: list[Any] = [None] * len(xs) if g is None else _blocks(g)
    if not len(xs) == len(ys) == len(ws) == len(gs):
        raise ValueError("X, y, sample_weight and group must have the same partitions")
    parts = [dask.delayed(tuple)([a, b, c, d]) for a, b, c, d in zip(xs, ys, ws, gs, strict=True)]
    futures = client.compute(parts)
    wait(futures)

    est = type(estimator)(**estimator.get_params(deep=False))
    classifier = getattr(est, "_estimator_type", None) == "classifier"
    stats = client.gather(client.map(_part_stats, futures, classifier=classifier, pure=False))
    total = sum(s["n"] for s in stats)
    if total == 0:
        raise ValueError("the data has no rows")
    total_weight = None if w is None else sum(s["w"] for s in stats)
    classes = None
    if classifier:
        classes = sorted({v for s in stats for v in s["labels"]}, key=lambda v: (str(type(v)), v))

    seed = int(np.random.default_rng(getattr(est, "random_state", 0) or 0).integers(2**31))
    ks = [int(np.ceil(sample_rows * s["n"] / total)) for s in stats]
    picked = [(f, k, seed + i) for i, (f, k) in enumerate(zip(futures, ks, strict=True)) if k > 0]
    samples = client.gather(
        [client.submit(_part_sample, f, k, sd, pure=False) for f, k, sd in picked]
    )
    sample_X = _concat([s[0] for s in samples])
    sample_y = np.concatenate([np.asarray(s[1]) for s in samples])

    schema = infer_schema(
        sample_X, categorical_features=getattr(est, "categorical_features", "auto")
    )
    cards = dict(cardinalities or {})
    for f in schema.features:
        top = [s["max"][f.source] for s in stats if f.source in s["max"]]
        if f.kind == "categorical" and f.categories is None and f.name not in cards and top:
            cards[f.name] = max(int(max(top)) + 1, f.cardinality)

    who = client.who_has(futures)
    holder = []
    for f in futures:
        holders = sorted(who[f.key])
        if not holders:
            raise RuntimeError(f"no worker holds partition {f.key}")
        holder.append(holders[0])
    if ranking:
        # Partitions sharing a query group go to one worker: the one holding
        # most of their rows (Dask moves the others there).
        comps = group_components([s["groups"] for s in stats])
        rows_at: dict[tuple[int, str], int] = {}
        for c, h, s in zip(comps, holder, stats, strict=True):
            rows_at[c, h] = rows_at.get((c, h), 0) + s["n"]
        best: dict[int, tuple[int, str]] = {}
        for (c, h), n in sorted(rows_at.items()):
            if c not in best or n > best[c][0]:
                best[c] = (n, h)
        holder = [best[c][1] for c in comps]
    by_worker: dict[str, tuple[list[Any], list[int]]] = {}
    start = 0
    for f, s, h in zip(futures, stats, holder, strict=True):
        mine = by_worker.setdefault(h, ([], []))
        mine[0].append(f)
        mine[1].append(start)
        start += s["n"]
    workers = sorted(by_worker)
    if getattr(est, "n_jobs", -1) in (None, -1):
        info = client.scheduler_info()["workers"]
        est.set_params(n_jobs=max(1, min(int(info[a]["nthreads"]) for a in workers)))

    if eval_set is not None:
        eval_set = tuple(_materialize(v) for v in eval_set)
    job = prepare(
        est,
        sample_X,
        sample_y,
        n_rows=total,
        total_weight=total_weight,
        classes=classes,
        cardinalities=cards,
        eval_set=eval_set,
        memory_limit=memory_limit,
        timeout=timeout,
    )
    with Rendezvous(len(workers), local_host(_host_of(workers[0])), timeout) as rdv:
        tasks = [
            client.submit(
                _worker_task,
                job,
                rank,
                *by_worker[addr],
                rdv.address,
                rdv.token,
                workers=[addr],
                allow_other_workers=False,
                pure=False,
            )
            for rank, addr in enumerate(workers)
        ]
        models = client.gather(tasks)
    model = BambooForestEstimator.from_bytes(models[0])
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=estimator.get_params()["n_jobs"])
    if getattr(estimator, "early_stopping", None) is not None:
        model.set_params(early_stopping=estimator.get_params()["early_stopping"])
    return model


def _predict_block(model: BambooForestEstimator, block: Any, method: str) -> np.ndarray:
    return np.asarray(getattr(model, method)(block))


def predict(estimator: BambooForestEstimator, X: Any, *, method: str = "predict") -> Any:
    """Apply a fitted estimator to the partitions of a Dask collection.

    Parameters
    ----------
    estimator : estimator
        A fitted estimator.
    X : dask.dataframe.DataFrame or dask.array.Array
        Rows to predict.
    method : str
        Estimator method: ``"predict"``, ``"predict_proba"``, ...

    Returns
    -------
    dask.array.Array
        The results, one row per input row (chunks of unknown size for DataFrames).
    """
    import dask
    import dask.array as da

    estimator._check_fitted()
    if not callable(getattr(estimator, method, None)) or method.startswith("_"):
        raise ValueError(f"{type(estimator).__name__} has no method {method!r}")
    sources: Sequence[str] = estimator._schema.sources
    probe = np.asarray(getattr(estimator, method)({n: np.zeros(1) for n in sources}))
    if getattr(X, "ndim", 2) == 2 and hasattr(X, "chunks") and len(X.chunks[1]) > 1:
        X = X.rechunk({1: -1})
    model = dask.delayed(estimator, pure=True)
    rows = X.chunks[0] if hasattr(X, "chunks") else [np.nan] * X.npartitions
    pieces = [
        da.from_delayed(
            dask.delayed(_predict_block)(model, block, method),
            shape=(n, *probe.shape[1:]),
            dtype=probe.dtype,
        )
        for block, n in zip(_blocks(X), rows, strict=True)
    ]
    return da.concatenate(pieces, axis=0)
