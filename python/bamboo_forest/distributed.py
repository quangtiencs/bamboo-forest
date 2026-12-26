"""Fitting on rows split across workers (Spark, Dask, Ray, ...).

Every worker runs the same learner on its rows and the statistics behind each
split are summed across workers, so each worker ends with the model one machine
grows from all the rows (up to floating-point summation order). This module
holds the steps every framework shares; framework front ends such as
:mod:`bamboo_forest.spark` only move data and run the workers:

1. On the driver, :func:`prepare` checks the estimator and learns the feature
   layout and the bins from a sample of the rows, giving a picklable :class:`Job`.
2. Every worker calls :func:`fit_worker` with the job, its chunks of rows and a
   function exchanging one string with the other workers (a barrier). Rows are
   binned chunk by chunk (one byte per value is kept), then the workers connect
   to each other over TCP and fit. Every worker returns the same model bytes,
   loadable with :meth:`BambooForestEstimator.from_bytes`.

:func:`fit_in_threads` runs the workers as threads of one process, which is how
the tests compare a distributed fit with a standalone one.

>>> import numpy as np
>>> from bamboo_forest import BoostRegressor
>>> from bamboo_forest.distributed import fit_in_threads, prepare
>>> rng = np.random.default_rng(0)
>>> X = rng.normal(size=(600, 3))
>>> y = X[:, 0] + 0.1 * rng.normal(size=600)
>>> est = BoostRegressor(n_estimators=20, subsample=1.0)
>>> job = prepare(est, X, y, n_rows=600)
>>> parts = [(X[:300], y[:300], None), (X[300:], y[300:], None)]
>>> model = fit_in_threads(job, parts)
>>> standalone = BoostRegressor(n_estimators=20, subsample=1.0).fit(X, y)
>>> bool(np.allclose(model.predict(X), standalone.predict(X)))
True
"""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from bamboo_forest import _core
from bamboo_forest._base import BambooForestEstimator, check_classification_target
from bamboo_forest._boost import (
    BoostClassifier,
    BoostRanker,
    BoostRegressor,
    check_group_ids,
)
from bamboo_forest._data import CoreColumn, Schema, to_core_columns
from bamboo_forest._forest import RandomForestClassifier, RandomForestRegressor
from bamboo_forest._history import StopInfo, _StopAdapter

__all__ = [
    "SUPPORTED",
    "Job",
    "Rendezvous",
    "exchange_with",
    "fit_in_threads",
    "fit_worker",
    "group_components",
    "group_keys",
    "local_host",
    "parse_bytes",
    "prepare",
    "worker_error",
]

#: Estimators that can be fitted on distributed rows.
SUPPORTED: tuple[type[BambooForestEstimator], ...] = (
    RandomForestClassifier,
    RandomForestRegressor,
    BoostClassifier,
    BoostRegressor,
    BoostRanker,
)

#: Prefix of a worker's message in the exchange when it cannot take part.
_FAILED = "!"

#: Errors re-raised with their type on every worker when one worker fails.
_ERRORS: dict[str, type[Exception]] = {
    e.__name__: e
    for e in (ValueError, TypeError, NotImplementedError, ConnectionError, MemoryError)
}


def worker_error(kind: str, message: str) -> Exception:
    """Rebuild an error reported by a worker: its type when a usual one, else RuntimeError.

    Parameters
    ----------
    kind : str
        Name of the exception type.
    message : str
        Its message.

    Returns
    -------
    Exception
        The error to raise.
    """
    return _ERRORS.get(kind, RuntimeError)(message)


@dataclass(frozen=True)
class Job:
    """Everything a worker needs: picklable, built by :func:`prepare`."""

    #: Core model kind.
    kind: str
    #: The core's plan: checked parameters and bins.
    plan: bytes
    #: Estimator metadata stored with the fitted model.
    metadata: str
    #: Feature layout (``Schema.to_dict()``).
    schema: dict[str, Any]
    #: Class labels of a classifier (sorted), else ``None``.
    classes: list[Any] | None
    #: Targets per row (regression with a 2-D ``y``).
    n_outputs: int
    #: Cardinality of every categorical feature, by name.
    cardinalities: dict[str, int]
    #: Validation rows given to every worker: ``(columns, y, sample_weight, group)``.
    eval_set: tuple[list[CoreColumn], np.ndarray, np.ndarray | None, np.ndarray | None] | None
    #: Shared by the workers of this fit; connections from others are refused.
    session: int
    #: Connections between neighbours (concurrent forest trees).
    lanes: int
    #: Seconds to wait for a connection or for another worker's data.
    timeout: float
    #: Bytes a worker may use for training, or ``None`` (no limit).
    memory_limit: int | None
    #: The estimator's ``early_stopping`` function (boosting), called by the
    #: first worker only; it travels with the job, so it must be picklable.
    early_stopping: Callable[[StopInfo], int | None] | None = None


_UNITS = {"": 1, "b": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def parse_bytes(value: int | str | None) -> int | None:
    """Parse a memory size: bytes, or a string such as ``"512m"`` / ``"4g"`` (powers of 1024).

    Parameters
    ----------
    value : int, str or None
        The size; ``None`` stays ``None`` (no limit).

    Returns
    -------
    int or None
        Bytes.
    """
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError(f"memory limit must be positive, got {value}")
        return int(value)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*", str(value).lower())
    if m is None:
        raise ValueError(f"cannot read the memory size {value!r} (examples: 1073741824, '4g')")
    size = int(float(m.group(1)) * _UNITS[m.group(2)])
    if size <= 0:
        raise ValueError(f"memory limit must be positive, got {value!r}")
    return size


def group_keys(group: Any) -> np.ndarray:
    """Query groups as ``uint64`` keys that every process computes alike.

    Integer ids are kept; other ids (strings, ...) are hashed with pandas'
    stable hash (``pandas.util.hash_array``), so that the rows of a group get
    the same key whatever worker reads them.

    Parameters
    ----------
    group : array-like of shape (n_rows,)
        Group ids.

    Returns
    -------
    ndarray of uint64
        One key per row.
    """
    g = np.asarray(group)
    if g.ndim != 1:
        raise ValueError(f"group must be 1-D, got shape {g.shape}")
    # Before choosing a key: a missing id would turn integer ids into floats
    # and their keys into hashes, unlike the same ids on another worker.
    check_group_ids(g)
    if g.dtype.kind == "u":
        return np.ascontiguousarray(g, dtype=np.uint64)
    if g.dtype.kind == "i" or (
        g.dtype.kind == "f" and np.all(np.isfinite(g)) and np.all(g == np.round(g))
    ):
        return np.ascontiguousarray(g, dtype=np.int64).view(np.uint64)
    try:
        import pandas.util
    except ImportError as e:
        raise TypeError(
            "group ids that are not integers need pandas in distributed fits (or pass integer ids)"
        ) from e
    # pandas >= 3 exports it through a module ``__getattr__`` (typed ``object``).
    hash_array = cast("Callable[[np.ndarray], np.ndarray]", pandas.util.hash_array)
    return np.ascontiguousarray(hash_array(g.astype(object)), dtype=np.uint64)


def group_components(part_groups: Sequence[np.ndarray]) -> list[int]:
    """Components of partitions linked by shared query groups.

    A ranking worker needs every row of a group: partitions that share a
    group must go to the same worker.

    Parameters
    ----------
    part_groups : sequence of ndarray
        The distinct group keys of every partition.

    Returns
    -------
    list of int
        For every partition, the index of the first partition of its component.
    """
    parent = list(range(len(part_groups)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if part_groups:
        keys = np.concatenate([np.asarray(g, dtype=np.uint64) for g in part_groups])
        owner = np.concatenate(
            [np.full(len(g), i, dtype=np.int64) for i, g in enumerate(part_groups)]
        )
        order = np.argsort(keys, kind="stable")
        keys, owner = keys[order], owner[order]
        same = np.flatnonzero(keys[1:] == keys[:-1])
        for j in same:
            a, b = root(int(owner[j])), root(int(owner[j + 1]))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(part_groups))]


def _reject(est: BambooForestEstimator) -> None:
    """Refuse what a distributed fit cannot reproduce, naming it."""
    if not isinstance(est, SUPPORTED):
        names = ", ".join(c.__name__ for c in SUPPORTED)
        raise NotImplementedError(
            f"{type(est).__name__} cannot be fitted on distributed rows; supported: {names}"
        )
    for name in ("text_features", "geo_features"):
        if getattr(est, name, None):
            raise NotImplementedError(
                f"{name} are not supported in distributed fits: derive the features first"
            )
    if getattr(est, "validation_fraction", None) is not None:
        raise NotImplementedError(
            "validation_fraction is not supported in distributed fits: hold out a "
            "validation set and pass eval_set"
        )


def prepare(
    estimator: BambooForestEstimator,
    X: Any,
    y: Any,
    *,
    n_rows: int,
    total_weight: float | None = None,
    classes: Sequence[Any] | None = None,
    cardinalities: Mapping[str, int] | None = None,
    eval_set: tuple[Any, ...] | None = None,
    memory_limit: int | str | None = None,
    timeout: float = 1800.0,
    lanes: int | None = None,
) -> Job:
    """Check ``estimator`` and learn the feature layout and bins from a sample.

    Parameters
    ----------
    estimator : estimator
        An unfitted :data:`SUPPORTED` estimator (it is not modified). Its
        ``n_jobs`` is the number of threads of every worker (-1: all cores).
    X : array-like or DataFrame
        A sample of the rows (the bins are learned from it, as a standalone fit
        learns them from a subsample of its rows).
    y : array-like
        Targets of the sample.
    n_rows : int
        Rows over every worker (resolves an integer ``max_samples``).
    total_weight : float, optional
        Sum of the sample weights over every worker, when weights are given
        (scales ``min_impurity_decrease``); defaults to ``n_rows``.
    classes : sequence, optional
        Every class label of a classifier; defaults to the labels of ``y``. A
        worker meeting another label fails.
    cardinalities : mapping, optional
        Cardinality (largest code + 1) of integer-coded categorical features,
        by column name, over every worker; defaults to the sample's. A worker
        meeting a larger code fails.
    eval_set : tuple, optional
        ``(X_val, y_val)`` or ``(X_val, y_val, sample_weight_val)``: validation
        rows given to every worker (boosting; early stopping). Rankers take
        ``(X_val, y_val, group_val)`` or ``(X_val, y_val, group_val,
        sample_weight_val)``.
    memory_limit : int or str, optional
        Bytes a worker may use for training, its binned rows included (e.g.
        ``"4g"``): fewer forest trees grow at once, and a worker that cannot
        grow one tree fails before training. ``None``: no limit.
    timeout : float
        Seconds to wait for a connection or for another worker's data.
    lanes : int, optional
        Concurrent forest trees at most (connections between neighbours);
        defaults to ``min(n_estimators, 32)`` for forests, 1 for boosting. Workers
        lower it to what every worker's threads and memory allow.

    Returns
    -------
    Job
        Send it to every worker of :func:`fit_worker`.
    """
    _reject(estimator)
    if int(n_rows) <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if not (np.isfinite(timeout) and timeout > 0):
        raise ValueError(f"timeout must be a positive number of seconds, got {timeout}")
    est: Any = type(estimator)(**estimator.get_params(deep=False))
    columns, y = est._prepare_fit(X, y)
    y = np.asarray(y)
    schema = est._schema
    for f in schema.features:
        if f.categories is not None:
            raise NotImplementedError(
                f"categorical feature {f.name!r} holds labels; distributed fits need integer "
                "codes (a vocabulary learned from a sample would miss categories): encode "
                "it first (e.g. Spark's StringIndexer)"
            )
    cards = {f.name: f.cardinality for f in schema.features if f.kind == "categorical"}
    for name, card in (cardinalities or {}).items():
        if name not in cards:
            raise ValueError(f"cardinalities: {name!r} is not a categorical feature")
        if int(card) < cards[name]:
            raise ValueError(
                f"cardinalities: {name!r} = {card}, but the sample has codes up to "
                f"{cards[name] - 1}"
            )
        cards[name] = int(card)
    for f in schema.features:
        if f.kind == "categorical":
            f.cardinality = cards[f.name]
    columns = [(name, kind, arr, cards.get(name, card)) for name, kind, arr, card in columns]
    labels: list[Any] | None = None
    if isinstance(est, (RandomForestClassifier, BoostClassifier)):
        check_classification_target(y)
        found = np.unique(y)
        if classes is not None:
            all_classes = np.unique(np.asarray(list(classes)))
            unknown = np.setdiff1d(found, all_classes)
            if unknown.size:
                raise ValueError(f"labels {unknown.tolist()} of the sample are not in classes")
            found = all_classes
        if len(found) < 2:
            raise ValueError("classification needs at least 2 classes")
        est.classes_ = found
        labels = found.tolist()
        n_outputs = 1
    else:
        y = y.astype(np.float64)
        if y.ndim > 2:
            raise ValueError(f"y must be 1-D or 2-D, got {y.ndim} dimensions")
        n_outputs = 1 if y.ndim == 1 else y.shape[1]
        if isinstance(est, RandomForestRegressor):
            est._single_output = y.ndim == 1
            est._n_targets = n_outputs
        else:
            est._n_outputs = n_outputs
    weight = float(n_rows if total_weight is None else total_weight)
    params = est._core_params()
    params.update(est._core_extra(int(n_rows), weight))
    plan = _core.DistributedPlan.fit(est._kind, columns, json.dumps(params))
    eval_data = None
    if eval_set is not None:
        eval_data = _eval_data(est, schema, labels, n_outputs, eval_set)
    if lanes is None:
        lanes = min(int(est.n_estimators), 32) if est._kind == "forest" else 1
    if int(lanes) < 1:
        raise ValueError(f"lanes must be at least 1, got {lanes}")
    return Job(
        kind=est._kind,
        plan=plan.to_bytes(),
        metadata=est._metadata(),
        schema=schema.to_dict(),
        classes=labels,
        n_outputs=n_outputs,
        cardinalities=cards,
        eval_set=eval_data,
        session=secrets.randbits(64),
        lanes=int(lanes),
        timeout=float(timeout),
        memory_limit=parse_bytes(memory_limit),
        early_stopping=getattr(est, "early_stopping", None),
    )


def _eval_data(
    est: BambooForestEstimator,
    schema: Schema,
    classes: list[Any] | None,
    n_outputs: int,
    eval_set: tuple[Any, ...],
) -> tuple[list[CoreColumn], np.ndarray, np.ndarray | None, np.ndarray | None]:
    if est._kind not in ("boost", "rank"):
        raise ValueError("eval_set is only used by boosting")
    columns = to_core_columns(eval_set[0], schema)
    if est._kind == "rank":
        if not isinstance(eval_set, (tuple, list)) or len(eval_set) not in (3, 4):
            raise ValueError(
                "eval_set must be (X_val, y_val, group_val) or "
                "(X_val, y_val, group_val, sample_weight_val)"
            )
        y = np.ascontiguousarray(eval_set[1], dtype=np.float64).ravel()
        w = None
        if len(eval_set) == 4 and eval_set[3] is not None:
            w = np.ascontiguousarray(eval_set[3], dtype=np.float64)
        return columns, y, w, group_keys(eval_set[2])
    if not isinstance(eval_set, (tuple, list)) or len(eval_set) not in (2, 3):
        raise ValueError("eval_set must be (X_val, y_val) or (X_val, y_val, sample_weight_val)")
    y = _encode_target(np.asarray(eval_set[1]), classes, n_outputs, "eval_set")
    w = None
    if len(eval_set) == 3 and eval_set[2] is not None:
        w = np.ascontiguousarray(eval_set[2], dtype=np.float64)
    return columns, y, w, None


def _encode_target(
    y: np.ndarray, classes: list[Any] | None, n_outputs: int, where: str
) -> np.ndarray:
    """Targets as the core takes them: class codes, or row-major float64 values."""
    if classes is not None:
        known = np.asarray(classes)
        y = np.asarray(y).ravel()
        idx = np.clip(np.searchsorted(known, y), 0, len(known) - 1)
        bad = known[idx] != y
        if np.any(bad):
            raise ValueError(
                f"{where}: label {y[bad][:1].tolist()[0]!r} is not one of the classes "
                f"{classes}; pass every label as classes="
            )
        return idx.astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    width = 1 if y.ndim == 1 else y.shape[1]
    if width != n_outputs or y.ndim > 2:
        raise ValueError(f"{where}: y has {width} outputs, expected {n_outputs}")
    return np.ascontiguousarray(y).ravel()


def _push(
    job: Job,
    plan: Any,
    shard: Any,
    schema: Schema,
    chunks: Iterable[tuple[Any, ...]],
) -> None:
    ranking = job.kind == "rank"
    for chunk in chunks:
        if len(chunk) not in (3, 4, 5):
            raise ValueError(
                "chunks are (X, y, sample_weight), (X, y, sample_weight, rows) or "
                "(X, y, sample_weight, rows, group)"
            )
        X, y, w = chunk[:3]
        rows = chunk[3] if len(chunk) >= 4 else None
        group = chunk[4] if len(chunk) == 5 else None
        if ranking and group is None:
            raise ValueError("a ranker needs chunks (X, y, sample_weight, rows, group)")
        if not ranking and group is not None:
            raise ValueError("query groups are only used by rankers")
        keys = None if group is None else group_keys(group)
        columns = to_core_columns(X, schema)
        for name, kind, arr, card in columns:
            if kind == "categorical" and len(arr):
                codes = np.asarray(arr)
                top = np.nanmax(codes) if codes.dtype.kind == "f" else codes.max()
                if np.isfinite(top) and top >= card:
                    raise ValueError(
                        f"categorical feature {name!r} has code {int(top)}, but its "
                        f"cardinality is {card}: pass cardinalities= to prepare"
                    )
        target = _encode_target(np.asarray(y), job.classes, job.n_outputs, "y")
        weight = None if w is None else np.ascontiguousarray(w, dtype=np.float64)
        if rows is None:
            shard.push(plan, columns, target, weight, group=keys)
        elif isinstance(rows, (int, np.integer)):
            shard.push(plan, columns, target, weight, row_start=int(rows), group=keys)
        else:
            ids = np.ascontiguousarray(rows, dtype=np.uint64)
            shard.push(plan, columns, target, weight, row_ids=ids, group=keys)


def fit_worker(
    job: Job,
    chunks: Iterable[tuple[Any, ...]],
    *,
    rank: int,
    exchange: Callable[[str], Sequence[str]],
    host: str = "127.0.0.1",
) -> bytes:
    """Fit on this worker's rows together with the other workers.

    Every worker of the fit calls it at the same time with the same ``job``.

    Parameters
    ----------
    job : Job
        From :func:`prepare`.
    chunks : iterable of tuples
        This worker's rows, chunk by chunk: ``(X, y, sample_weight)``, ``(X, y,
        sample_weight, rows)`` or ``(X, y, sample_weight, rows, group)``
        (``sample_weight`` may be ``None``,
        for every chunk of every worker or for none). Each chunk is binned and
        can be released before the next one is read. ``rows`` numbers the rows:
        the number of the first one (the others follow), or one per row; they
        must be unique over every worker and stable (e.g. positions in the data
        set), and row sampling keys on them, so that the model does not depend
        on which worker holds a row. Without numbers (every chunk of every
        worker, or none, has them) rows are numbered by worker in rank order:
        the model then depends on how rows are split. Rankers need the query
        ``group`` of every row (``rows`` may then be ``None``), and every row of
        a group on the same worker.
    rank : int
        This worker's number, ``0 .. world_size - 1``.
    exchange : callable
        Called once with this worker's string; returns the strings of every
        worker in rank order (a barrier: Spark's ``BarrierTaskContext.allGather``,
        or any rendezvous).
    host : str
        Address of this worker that the others can reach; a port is chosen on it.

    Returns
    -------
    bytes
        The fitted estimator, the same on every worker
        (:meth:`BambooForestEstimator.from_bytes`).
    """
    schema = Schema.from_dict(job.schema)
    plan = _core.DistributedPlan.from_bytes(job.plan)
    listener = None
    try:
        shard = _core.DistributedShard(plan)
        _push(job, plan, shard, schema, chunks)
        listener = _core.Listener(f"{_bracket(host)}:0", host)
        mine = listener.address
    except Exception as e:  # reported to every worker by the exchange below
        shard, failure = None, e
        kind = "ConnectionError" if isinstance(e, ConnectionError) else type(e).__name__
        mine = f"{_FAILED}{kind}:{e}"
    else:
        failure = None
    peers = list(exchange(mine))
    if not 0 <= rank < len(peers) or peers[rank] != mine:
        raise RuntimeError(f"the exchange returned {len(peers)} entries without this worker's")
    for i, p in enumerate(peers):
        if p.startswith(_FAILED):
            if failure is not None and i == rank:
                raise failure
            kind, _, message = p[len(_FAILED) :].partition(":")
            raise worker_error(kind, f"worker {i} failed before training: {message}")
    assert shard is not None
    assert listener is not None
    ev = job.eval_set
    model = _core.distributed_fit(
        plan,
        shard,
        listener,
        rank,
        peers,
        job.lanes,
        job.timeout,
        job.session,
        memory_limit=job.memory_limit,
        eval_columns=None if ev is None else ev[0],
        eval_y=None if ev is None else ev[1],
        eval_sample_weight=None if ev is None else ev[2],
        eval_group=None if ev is None else ev[3],
        early_stopping=None if job.early_stopping is None else _StopAdapter(job.early_stopping),
    )
    return model.to_bytes(job.metadata)


def _bracket(host: str) -> str:
    """``[::1]`` for IPv6 addresses, as ``host:port`` needs."""
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


class _Exchange:
    """In-process barrier exchanging one string per worker."""

    def __init__(self, world: int, timeout: float) -> None:
        self._values: list[str] = [""] * world
        self._barrier = threading.Barrier(world, timeout=timeout)

    def __call__(self, rank: int, value: str) -> list[str]:
        self._values[rank] = value
        self._barrier.wait()
        return list(self._values)


def fit_in_threads(
    job: Job, parts: Sequence[tuple[Any, ...]], *, host: str = "127.0.0.1"
) -> BambooForestEstimator:
    """Run one worker per part as threads of this process, connected over TCP.

    Parameters
    ----------
    job : Job
        From :func:`prepare`.
    parts : sequence of tuples
        The rows of each worker: ``(X, y, sample_weight)``, ``(X, y,
        sample_weight, rows)`` or ``(X, y, sample_weight, rows, group)`` (see
        :func:`fit_worker`).
    host : str
        Loopback address the workers listen on.

    Returns
    -------
    estimator
        The fitted estimator (every worker's model is checked to be the same).
    """
    if not parts:
        raise ValueError("at least one part is needed")
    world = len(parts)
    exchange = _Exchange(world, job.timeout)
    results: list[bytes | BaseException | None] = [None] * world

    def run(rank: int) -> None:
        try:
            results[rank] = fit_worker(
                job,
                [parts[rank]],
                rank=rank,
                exchange=lambda s: exchange(rank, s),
                host=host,
            )
        except BaseException as e:  # re-raised by the caller below
            results[rank] = e

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in results:
        if isinstance(r, BaseException):
            raise r
    first = results[0]
    assert isinstance(first, bytes)
    if any(r != first for r in results):
        raise RuntimeError("internal error: workers returned different models")
    model = BambooForestEstimator.from_bytes(first)
    if job.early_stopping is not None:
        model.set_params(early_stopping=job.early_stopping)
    return model


# -- rendezvous -----------------------------------------------------------------
#
# Frameworks without a barrier of their own (Dask, Ray) exchange the workers'
# strings through a small TCP server on the driver. A message is a 4-byte
# big-endian length and UTF-8 JSON: a worker sends {"token", "rank", "value"},
# and once every rank has arrived the server answers each with the list of values.

_MAX_FRAME = 1 << 24


def _send_frame(sock: socket.socket, obj: Any) -> None:
    data = json.dumps(obj).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("the connection closed")
        buf += chunk
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> Any:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    if n > _MAX_FRAME:
        raise ConnectionError("message too large")
    return json.loads(_recv_exact(sock, n))


class Rendezvous:
    """A barrier on the driver: collects one string per worker, then sends all.

    Workers call :func:`exchange_with` with :attr:`address` and :attr:`token`.
    Connections without the token are dropped; a rank that connects again (a
    retried task) replaces its earlier value.

    Parameters
    ----------
    world : int
        Number of workers.
    host : str
        Address of the driver that the workers can reach.
    timeout : float
        Seconds the server waits for every worker.
    """

    def __init__(self, world: int, host: str, timeout: float = 1800.0) -> None:
        if world < 1:
            raise ValueError(f"world must be at least 1, got {world}")
        self.world = world
        self.token = secrets.token_hex(16)
        self._server = socket.create_server((host, 0))
        self._server.settimeout(0.2)
        self.address = f"{_bracket(host)}:{self._server.getsockname()[1]}"
        self._deadline = time.monotonic() + timeout
        self._stop = threading.Event()
        self.error: str | None = None
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        waiting: dict[int, tuple[socket.socket, str]] = {}
        try:
            while len(waiting) < self.world:
                if self._stop.is_set():
                    return
                if time.monotonic() > self._deadline:
                    self.error = f"only {len(waiting)} of {self.world} workers arrived in time"
                    return
                try:
                    conn, _ = self._server.accept()
                except TimeoutError:
                    continue
                try:
                    conn.settimeout(10.0)
                    msg = _recv_frame(conn)
                    rank = int(msg["rank"])
                    if msg.get("token") != self.token or not 0 <= rank < self.world:
                        raise ValueError("stranger")
                except (OSError, ValueError, KeyError, TypeError):
                    conn.close()
                    continue
                old = waiting.pop(rank, None)
                if old is not None:
                    old[0].close()
                waiting[rank] = (conn, str(msg["value"]))
            values = [waiting[r][1] for r in range(self.world)]
            for conn, _ in waiting.values():
                # A worker gone meanwhile fails on its own; tell the others.
                with contextlib.suppress(OSError):
                    _send_frame(conn, values)
        finally:
            for conn, _ in waiting.values():
                conn.close()
            self._server.close()

    def close(self) -> None:
        """Stop the server (workers still waiting get a connection error)."""
        self._stop.set()
        self._thread.join()

    def __enter__(self) -> Rendezvous:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def exchange_with(
    address: str, token: str, rank: int, value: str, timeout: float = 1800.0
) -> list[str]:
    """Send ``value`` to a :class:`Rendezvous`; return every worker's value, by rank.

    Parameters
    ----------
    address : str
        :attr:`Rendezvous.address`.
    token : str
        :attr:`Rendezvous.token`.
    rank : int
        This worker's number.
    value : str
        This worker's string.
    timeout : float
        Seconds to wait for the other workers.

    Returns
    -------
    list of str
        The values of every worker.
    """
    host, _, port = address.rpartition(":")
    deadline = time.monotonic() + timeout
    while True:
        try:
            sock = socket.create_connection((host.strip("[]"), int(port)), timeout=10.0)
            break
        except OSError as e:
            if time.monotonic() > deadline:
                raise ConnectionError(f"cannot reach the rendezvous at {address}: {e}") from e
            time.sleep(0.2)
    with sock:
        sock.settimeout(max(1.0, deadline - time.monotonic()))
        _send_frame(sock, {"token": token, "rank": rank, "value": value})
        try:
            values = _recv_frame(sock)
        except (OSError, ConnectionError) as e:
            raise ConnectionError(
                f"the rendezvous at {address} closed before every worker arrived"
            ) from e
    return [str(v) for v in values]


def local_host(toward: str | None = None) -> str:
    """Address of this machine that ``toward`` (a host) can reach.

    Parameters
    ----------
    toward : str, optional
        A host the address must be reachable from; loopback when it is one or
        ``None``.

    Returns
    -------
    str
        An IP address.
    """
    if toward is None or toward in ("localhost", "127.0.0.1", "::1"):
        return "127.0.0.1"
    try:
        family = socket.AF_INET6 if ":" in toward else socket.AF_INET
        with socket.socket(family, socket.SOCK_DGRAM) as s:
            s.connect((toward, 9))  # no packet is sent
            return str(s.getsockname()[0])
    except OSError:
        return socket.gethostbyname(socket.gethostname())
