"""Fit and apply Bamboo Forest models on Ray Datasets.

:func:`fit` trains any estimator of :data:`bamboo_forest.distributed.SUPPORTED`
on a ``ray.data.Dataset``: the Dataset's blocks are split between Ray tasks that
run at once (a placement group reserves them), every task bins its blocks one
by one (Arrow tables, numerical columns without copies), then the tasks sum
their statistics over TCP, so the model is the one a single machine grows from
all the rows (see :mod:`bamboo_forest.distributed`). The result is an ordinary
fitted estimator; :func:`transform` applies it to a Dataset.

Feature columns are numbers or booleans; categorical features are integer
codes declared with the estimator's ``categorical_features``. The label of a
classifier may be of any type.

Ray is imported when these functions run, never by ``import bamboo_forest``.
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from typing import Any

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._data import arrow_columns, column_as_array, infer_schema
from bamboo_forest.distributed import (
    Rendezvous,
    exchange_with,
    fit_worker,
    group_components,
    group_keys,
    local_host,
    prepare,
)

__all__ = ["fit", "transform"]


def _block_stats(
    table: Any, label: str, weight: str | None, classifier: bool, group: str | None
) -> dict[str, Any]:
    """Rows, weight sum, labels, query groups and column maxima of one block."""
    cols = arrow_columns(table)
    out: dict[str, Any] = {"n": table.num_rows}
    if group is not None:
        out["groups"] = np.unique(group_keys(np.asarray(cols[group])))
    out["w"] = None if weight is None else float(np.sum(cols[weight]))
    if classifier:
        labels = cols[label]
        if any(v is None for v in np.asarray(labels, dtype=object).tolist()):
            raise ValueError(f"label column {label!r} has null values")
        out["labels"] = np.unique(np.asarray(labels)).tolist()
    maxima: dict[str, float] = {}
    for name, arr in cols.items():
        arr = np.asarray(arr)
        if arr.dtype.kind in "iuf" and arr.size:
            top = np.nanmax(arr) if arr.dtype.kind == "f" else arr.max()
            if np.isfinite(top):
                maxima[name] = float(top)
    out["max"] = maxima
    return out


def _block_sample(table: Any, k: int, seed: int) -> Any:
    n = table.num_rows
    idx = np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))
    return table.take(idx).to_pandas()


def _worker(
    job: Any,
    rank: int,
    refs: list[Any],
    starts: list[int],
    columns: tuple[str, str | None, str | None],
    address: str,
    token: str,
) -> bytes:
    import ray

    label, weight, group = columns  # label, sample weight and query group columns

    def chunks() -> Any:
        # One block at a time: it is binned, then released.
        for ref, start in zip(refs, starts, strict=True):
            table = ray.get(ref)
            y = column_as_array(table, label)
            w = None if weight is None else column_as_array(table, weight)
            if group is None:
                yield table, y, w, start
            else:
                yield table, y, w, start, column_as_array(table, group)

    return fit_worker(
        job,
        chunks(),
        rank=rank,
        exchange=lambda s: exchange_with(address, token, rank, s, job.timeout),
        host=ray.util.get_node_ip_address(),
    )


def _ranking_blocks(part_groups: list[Any], rows: list[int], workers: int) -> list[np.ndarray]:
    """Blocks of every task when blocks sharing a query group must stay together.

    Components of linked blocks, in order of their first block, are dealt to
    the tasks balanced by rows (a task may get none when there are fewer
    components than tasks).
    """
    comps = group_components(part_groups)
    members: dict[int, list[int]] = {}
    for i, c in enumerate(comps):
        members.setdefault(c, []).append(i)
    total = max(1, sum(rows))
    out: list[list[int]] = [[] for _ in range(workers)]
    done = 0
    for c in sorted(members):
        n = sum(rows[i] for i in members[c])
        # The task whose share of the rows holds this component's middle row.
        task = min(workers - 1, int((done + n / 2) * workers / total))
        out[task].extend(members[c])
        done += n
    return [np.asarray(sorted(b), dtype=np.int64) for b in out]


def _feature_names(ds: Any, features_col: str | Sequence[str] | None, skip: set[str]) -> list[str]:
    import pyarrow as pa

    schema = ds.schema()
    types = dict(zip(schema.names, schema.types, strict=True))
    if features_col is None:
        names = [n for n in schema.names if n not in skip]
    elif isinstance(features_col, str):
        names = [features_col]
    else:
        names = list(features_col)
    if not names:
        raise ValueError("no feature columns")
    for name in names:
        if name not in types:
            raise ValueError(f"no column {name!r} in the Dataset")
        t = types[name]
        if not isinstance(t, pa.DataType) or not (
            pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)
        ):
            raise TypeError(
                f"feature column {name!r} has type {t}: features must be numbers or booleans "
                "(encode strings as integer codes first; split tensor columns into columns)"
            )
    return names


def fit(
    estimator: BambooForestEstimator,
    dataset: Any,
    *,
    label_col: str = "label",
    features_col: str | Sequence[str] | None = None,
    weight_col: str | None = None,
    group_col: str | None = None,
    eval_ds: Any = None,
    num_workers: int | None = None,
    cpus_per_worker: int | None = None,
    sample_rows: int = 200_000,
    memory_limit: int | str | None = None,
    timeout: float = 1800.0,
) -> BambooForestEstimator:
    """Fit ``estimator`` on the rows of a Ray Dataset.

    Parameters
    ----------
    estimator : estimator
        An unfitted :data:`bamboo_forest.distributed.SUPPORTED` estimator (not
        modified). With ``n_jobs=-1`` (the default) every task uses
        ``cpus_per_worker`` threads; another value is the threads of every task.
    dataset : ray.data.Dataset
        Training rows. Rows are numbered by their position in the Dataset, so
        the same Dataset gives the same model whatever ``num_workers`` (a
        Dataset whose block order varies between runs, without
        ``preserve_order``, gives the same model only without row sampling).
    label_col : str
        Target column.
    features_col : str or list of str, optional
        Feature column(s); default: every column but the label and the weight.
    weight_col : str, optional
        Sample weight column.
    group_col : str, optional
        Query group column (rankers only, required by them). Blocks sharing a
        group go to the same task: keep the rows of a group in one block, or in
        neighbouring ones (sorted by group).
    eval_ds : ray.data.Dataset, optional
        Validation rows (boosting, early stopping), collected on the driver and
        given to every task: keep it small.
    num_workers : int, optional
        Tasks of the fit; default: one per node of the cluster.
    cpus_per_worker : int, optional
        CPUs reserved for every task; default: the CPUs of the smallest node.
        All tasks must fit in the cluster at once.
    sample_rows : int
        Rows sampled on the driver to learn the feature layout and the bins.
    memory_limit : int or str, optional
        Bytes a task may use for training (e.g. ``"4g"``); default: no limit.
    timeout : float
        Seconds to wait for the tasks to start, for a connection or for another
        task's data.

    Returns
    -------
    estimator
        The fitted estimator (a new object).
    """
    import ray
    import ray.exceptions
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    columns = set(dataset.schema().names)
    if label_col not in columns:
        raise ValueError(f"no label column {label_col!r} in the Dataset")
    if weight_col is not None and weight_col not in columns:
        raise ValueError(f"no weight column {weight_col!r} in the Dataset")
    ranking = getattr(estimator, "_kind", None) == "rank"
    if ranking and group_col is None:
        raise ValueError(f"{type(estimator).__name__} needs group_col (the query groups)")
    if not ranking and group_col is not None:
        raise ValueError("group_col is only used by rankers")
    if group_col is not None and group_col not in columns:
        raise ValueError(f"no group column {group_col!r} in the Dataset")
    skip = {label_col} | ({weight_col} if weight_col else set())
    skip |= {group_col} if group_col else set()
    names = _feature_names(dataset, features_col, skip)
    if any(c in names for c in skip):
        raise ValueError("the label, weight and group columns cannot be features")
    keep = [*names, label_col, *([weight_col] if weight_col else [])]
    keep += [group_col] if group_col else []

    nodes = [n for n in ray.nodes() if n.get("Alive") and n["Resources"].get("CPU", 0) > 0]
    if not nodes:
        raise RuntimeError("no Ray node with CPUs")
    workers = int(num_workers or len(nodes))
    cpus = int(cpus_per_worker or min(n["Resources"]["CPU"] for n in nodes))
    if workers < 1 or cpus < 1:
        raise ValueError("num_workers and cpus_per_worker must be at least 1")

    est = type(estimator)(**estimator.get_params(deep=False))
    classifier = getattr(est, "_estimator_type", None) == "classifier"
    stats_fn = ray.remote(_block_stats)
    data = dataset.select_columns(keep)
    refs = data.to_arrow_refs()
    stats = ray.get(
        [stats_fn.remote(r, label_col, weight_col, classifier, group_col) for r in refs]
    )
    if sum(1 for s in stats if s["n"]) < workers:
        # Too few blocks for every task to get rows: split them (order kept).
        refs = data.repartition(workers).to_arrow_refs()
        stats = ray.get(
            [stats_fn.remote(r, label_col, weight_col, classifier, group_col) for r in refs]
        )
    total = sum(s["n"] for s in stats)
    if total == 0:
        raise ValueError("the Dataset has no rows")
    total_weight = None if weight_col is None else sum(s["w"] for s in stats)
    classes = None
    if classifier:
        classes = sorted({v for s in stats for v in s["labels"]}, key=lambda v: (str(type(v)), v))

    seed = int(np.random.default_rng(getattr(est, "random_state", 0) or 0).integers(2**31))
    sample_fn = ray.remote(_block_sample)
    picked = [
        sample_fn.remote(r, int(np.ceil(sample_rows * s["n"] / total)), seed + i)
        for i, (r, s) in enumerate(zip(refs, stats, strict=True))
        if s["n"]
    ]
    import pandas as pd  # a dependency of Ray Data

    sample = pd.concat(ray.get(picked))
    sample_X, sample_y = sample[names], sample[label_col].to_numpy()
    schema = infer_schema(
        sample_X, categorical_features=getattr(est, "categorical_features", "auto")
    )
    cards: dict[str, int] = {}
    for f in schema.features:
        top = [s["max"][f.source] for s in stats if f.source in s["max"]]
        if f.kind == "categorical" and f.categories is None and top:
            cards[f.name] = max(int(max(top)) + 1, f.cardinality)

    if getattr(est, "n_jobs", -1) in (None, -1):
        est.set_params(n_jobs=cpus)

    eval_set = None
    if eval_ds is not None:
        ev = eval_ds.select_columns(keep).to_pandas()
        ev_w = None if weight_col is None else ev[weight_col].to_numpy()
        eval_set = (ev[names], ev[label_col].to_numpy(), ev_w)
        if group_col is not None:
            eval_set = (ev[names], ev[label_col].to_numpy(), ev[group_col].to_numpy(), ev_w)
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

    # Consecutive blocks per task, balanced by rows; rows numbered by position.
    starts = np.concatenate([[0], np.cumsum([s["n"] for s in stats])])
    if ranking:
        groups = _ranking_blocks([s["groups"] for s in stats], [s["n"] for s in stats], workers)
    else:
        bounds = np.searchsorted(starts[1:], np.linspace(0, total, workers + 1)[1:-1], side="left")
        groups = (
            np.split(np.arange(len(refs)), bounds + 1) if workers > 1 else [np.arange(len(refs))]
        )
    pg = placement_group([{"CPU": cpus}] * workers, strategy="SPREAD")
    try:
        ready, _ = ray.wait([pg.ready()], timeout=timeout)
        if not ready:
            raise RuntimeError(
                f"Ray could not reserve {workers} tasks of {cpus} CPUs within {timeout} s: "
                "lower num_workers or cpus_per_worker"
            )
        worker_fn = ray.remote(_worker)
        with Rendezvous(workers, local_host(ray.util.get_node_ip_address()), timeout) as rdv:
            tasks = [
                worker_fn.options(
                    num_cpus=cpus,
                    max_retries=0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg, placement_group_bundle_index=rank
                    ),
                ).remote(
                    job,
                    rank,
                    [refs[i] for i in group],
                    [int(starts[i]) for i in group],
                    (label_col, weight_col, group_col),
                    rdv.address,
                    rdv.token,
                )
                for rank, group in enumerate(groups)
            ]
            try:
                models = ray.get(tasks)
            except ray.exceptions.RayTaskError as e:
                raise e.as_instanceof_cause() from None
    finally:
        remove_placement_group(pg)
    model = BambooForestEstimator.from_bytes(models[0])
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=estimator.get_params()["n_jobs"])
    if getattr(estimator, "early_stopping", None) is not None:
        model.set_params(early_stopping=estimator.get_params()["early_stopping"])
    return model


#: The model a Ray worker process last loaded, by fit token.
_LOADED: dict[str, BambooForestEstimator] = {}


def transform(
    estimator: BambooForestEstimator,
    dataset: Any,
    *,
    output_col: str = "prediction",
    method: str = "predict",
) -> Any:
    """Add the predictions of a fitted estimator as a column of a Ray Dataset.

    Parameters
    ----------
    estimator : estimator
        A fitted estimator.
    dataset : ray.data.Dataset
        Rows to predict; holds the estimator's feature columns.
    output_col : str
        Name of the new column.
    method : str
        Estimator method: ``"predict"``, ``"predict_proba"``, ... Two-dimensional
        results become lists of doubles.

    Returns
    -------
    ray.data.Dataset
        ``dataset`` with ``output_col`` appended (lazily).
    """
    estimator._check_fitted()
    if not callable(getattr(estimator, method, None)) or method.startswith("_"):
        raise ValueError(f"{type(estimator).__name__} has no method {method!r}")
    if output_col in dataset.schema().names:
        raise ValueError(f"column {output_col!r} already exists")
    features = list(estimator._schema.sources)
    missing = set(features) - set(dataset.schema().names)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    payload = estimator.to_bytes()
    token = secrets.token_hex(16)

    def apply(batch: Any) -> Any:
        import pyarrow as pa

        model = _LOADED.get(token)
        if model is None:
            model = BambooForestEstimator.from_bytes(payload)
            _LOADED.clear()
            _LOADED[token] = model
        X = pa.table([batch.column(n) for n in features], names=features)
        pred = np.asarray(getattr(model, method)(X))
        if pred.ndim == 2:
            k = pred.shape[1]
            offsets = pa.array(np.arange(0, len(pred) * k + 1, k, dtype=np.int32))
            col = pa.ListArray.from_arrays(offsets, pa.array(pred.ravel(), pa.float64()))
        else:
            col = pa.array(pred.tolist() if pred.dtype.kind == "O" else pred)
        return batch.append_column(output_col, col)

    return dataset.map_batches(apply, batch_format="pyarrow")
