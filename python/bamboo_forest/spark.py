"""Fit and apply Bamboo Forest models on Spark DataFrames (PySpark >= 3.5).

:func:`fit` trains any estimator of :data:`bamboo_forest.distributed.SUPPORTED`
on the rows of a DataFrame in one barrier stage: every task bins its partition
chunk by chunk (Arrow batches, numerical columns without copies) and the tasks
sum their statistics over TCP, so the model is the one a single machine grows
from all the rows (see :mod:`bamboo_forest.distributed`). The result is an
ordinary fitted estimator; :func:`transform` applies it to a DataFrame.

Feature columns are numbers, booleans, fixed-length arrays of numbers or
``pyspark.ml`` vectors (expanded to one feature per element, named
``name[i]``). Categorical features are integer codes declared with the
estimator's ``categorical_features`` (encode strings first, e.g. with
``StringIndexer``). The label of a classifier may be of any type.

PySpark is imported when these functions run, never by ``import bamboo_forest``;
the executors need ``bamboo_forest`` and ``pyarrow`` installed.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from bamboo_forest._base import BambooForestEstimator
from bamboo_forest._data import infer_schema
from bamboo_forest.distributed import Job, fit_worker, prepare, worker_error

__all__ = ["fit", "transform"]

#: Column of the row numbers added during a fit.
_ROW = "__bamboo_forest_row"


def _spark() -> Any:
    try:
        import pyspark
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("bamboo_forest.spark needs pyspark >= 3.5") from e
    major, minor = (int(v) for v in re.findall(r"\d+", pyspark.__version__)[:2])
    if (major, minor) < (3, 5):
        raise ImportError(f"bamboo_forest.spark needs pyspark >= 3.5, found {pyspark.__version__}")
    return pyspark


def _feature_columns(
    df: Any, features_col: str | Sequence[str] | None, skip: set[str]
) -> tuple[list[Any], list[str], set[str]]:
    """List the Spark columns of the features, arrays and vectors expanded.

    Returns the columns, the feature names, and the names that are columns of
    ``df`` used unchanged.
    """
    from pyspark.ml.functions import vector_to_array
    from pyspark.ml.linalg import VectorUDT
    from pyspark.sql import functions as F  # noqa: N812
    from pyspark.sql import types as T  # noqa: N812

    if features_col is None:
        names = [f.name for f in df.schema.fields if f.name not in skip]
    elif isinstance(features_col, str):
        names = [features_col]
    else:
        names = list(features_col)
    if not names:
        raise ValueError("no feature columns")
    fields = {f.name: f.dataType for f in df.schema.fields}
    arrays: dict[str, Any] = {}
    for name in names:
        if name not in fields:
            raise ValueError(f"no column {name!r} in the DataFrame")
        dt = fields[name]
        if isinstance(dt, VectorUDT):
            arrays[name] = vector_to_array(_col(name))
        elif isinstance(dt, T.ArrayType):
            if not isinstance(dt.elementType, (T.NumericType, T.BooleanType)):
                raise TypeError(f"array column {name!r} must hold numbers")
            arrays[name] = _col(name).cast(T.ArrayType(T.DoubleType()))
    sizes: dict[str, int] = {}
    if arrays:
        aggs = []
        for col in arrays.values():
            aggs += [
                F.min(F.size(col)).alias(f"lo{len(aggs)}"),
                F.max(F.size(col)).alias(f"hi{len(aggs)}"),
            ]
        row = df.agg(*aggs).first()
        for i, name in enumerate(arrays):
            lo, hi = row[2 * i], row[2 * i + 1]
            # size() of a null array is -1 (or null): rows without the array are missing values.
            lo = hi if lo is None or lo < 0 else lo
            if hi is None or hi <= 0 or lo != hi:
                raise ValueError(
                    f"column {name!r} must hold arrays of one length, found {lo}..{hi}"
                )
            sizes[name] = int(hi)
    columns, out_names, plain = [], [], set()
    for name in names:
        dt = fields[name]
        if name in arrays:
            for i in range(sizes[name]):
                columns.append(arrays[name].getItem(i).alias(f"{name}[{i}]"))
                out_names.append(f"{name}[{i}]")
        elif isinstance(dt, (T.BooleanType, T.DecimalType)):
            columns.append(_col(name).cast("double").alias(name))
            out_names.append(name)
        elif isinstance(dt, T.NumericType):
            columns.append(_col(name))
            out_names.append(name)
            plain.add(name)
        else:
            raise TypeError(
                f"feature column {name!r} has type {dt.simpleString()}: features must be "
                "numbers, booleans, arrays of numbers or vectors (encode strings as integer "
                "codes first, e.g. with StringIndexer)"
            )
    return columns, out_names, plain


def _col(name: str) -> Any:
    """Refer to a column by its exact name (dots and brackets are not paths)."""
    from pyspark.sql import functions as F  # noqa: N812

    return F.col("`" + name.replace("`", "``") + "`")


def _task_cpus(spark: Any) -> int:
    return max(1, int(spark.sparkContext.getConf().get("spark.task.cpus", "1")))


def fit(
    estimator: BambooForestEstimator,
    df: Any,
    *,
    label_col: str = "label",
    features_col: str | Sequence[str] | None = None,
    weight_col: str | None = None,
    group_col: str | None = None,
    eval_df: Any = None,
    num_workers: int | None = None,
    sample_rows: int = 200_000,
    memory_limit: int | str | None = None,
    timeout: float = 1800.0,
) -> BambooForestEstimator:
    """Fit ``estimator`` on the rows of a Spark DataFrame.

    Parameters
    ----------
    estimator : estimator
        An unfitted :data:`bamboo_forest.distributed.SUPPORTED` estimator (not
        modified). With ``n_jobs=-1`` (the default) every task uses
        ``spark.task.cpus`` threads; another value is the threads of every task.
    df : pyspark.sql.DataFrame
        Training rows. They are read several times (counts, sample, fit):
        cache ``df`` when it is expensive to compute. Rows are numbered from its
        partitions, so the same ``df`` gives the same model whatever
        ``num_workers``.
    label_col : str
        Target column.
    features_col : str or list of str, optional
        Feature column(s); default: every column but the label and the weight.
    weight_col : str, optional
        Sample weight column.
    group_col : str, optional
        Query group column (rankers only, required by them). Rows are
        partitioned by group, so every group is on one task; integer ids are
        kept, others hashed (``xxhash64``).
    eval_df : pyspark.sql.DataFrame, optional
        Validation rows (boosting, early stopping), collected on the driver and
        given to every task: keep it small.
    num_workers : int, optional
        Tasks of the barrier stage; default: every task slot of the cluster
        (``defaultParallelism``). All must run at once.
    sample_rows : int
        Rows sampled on the driver to learn the feature layout and the bins.
    memory_limit : int or str, optional
        Bytes a task may use for training (e.g. ``"4g"``); default: no limit.
    timeout : float
        Seconds to wait for a connection or for another task's data.

    Returns
    -------
    estimator
        The fitted estimator (a new object).
    """
    _spark()
    from pyspark.sql import functions as F  # noqa: N812

    spark = df.sparkSession
    fields = {f.name: f.dataType for f in df.schema.fields}
    if label_col not in fields:
        raise ValueError(f"no label column {label_col!r} in the DataFrame")
    if weight_col is not None and weight_col not in fields:
        raise ValueError(f"no weight column {weight_col!r} in the DataFrame")
    ranking = getattr(estimator, "_kind", None) == "rank"
    if ranking and group_col is None:
        raise ValueError(f"{type(estimator).__name__} needs group_col (the query groups)")
    if not ranking and group_col is not None:
        raise ValueError("group_col is only used by rankers")
    if group_col is not None and group_col not in fields:
        raise ValueError(f"no group column {group_col!r} in the DataFrame")
    skip = {label_col} | ({weight_col} if weight_col else set())
    skip |= {group_col} if group_col else set()
    columns, names, _ = _feature_columns(df, features_col, skip)
    if any(c in names for c in skip):
        raise ValueError("the label, weight and group columns cannot be features")
    extra = [_col(label_col)]
    if weight_col is not None:
        extra.append(_col(weight_col).cast("double").alias(weight_col))
    if group_col is not None:
        extra.append(_group_key(_col(group_col), fields[group_col]).alias(group_col))
    data = df.select(*columns, *extra)

    est = type(estimator)(**estimator.get_params(deep=False))
    user_jobs = getattr(est, "n_jobs", -1)
    if user_jobs in (None, -1):
        est.set_params(n_jobs=_task_cpus(spark))
    classifier = getattr(est, "_estimator_type", None) == "classifier"

    aggs = [F.count(F.lit(1)).alias("n")]
    if weight_col is not None:
        aggs.append(F.sum(_col(weight_col)).alias("w"))
    stats = data.agg(*aggs).first()
    n_rows = int(stats["n"])
    if n_rows == 0:
        raise ValueError("the DataFrame has no rows")
    total_weight = None if weight_col is None else float(stats["w"] or 0.0)
    classes = None
    if classifier:
        labels = [r[0] for r in data.select(_col(label_col)).distinct().collect()]
        if any(v is None for v in labels):
            raise ValueError(f"label column {label_col!r} has null values")
        classes = labels

    fraction = min(1.0, 1.1 * sample_rows / n_rows)
    seed = int(np.random.default_rng(getattr(est, "random_state", 0) or 0).integers(2**31))
    sample = data.sample(fraction=fraction, seed=seed) if fraction < 1.0 else data
    sample = sample.limit(sample_rows).toPandas()
    if len(sample) == 0:
        sample = data.limit(sample_rows).toPandas()
    sample_X = sample[names]
    sample_y = sample[label_col].to_numpy()
    schema = infer_schema(
        sample_X, categorical_features=getattr(est, "categorical_features", "auto")
    )
    # Cardinality of integer-coded categorical features over every row.
    coded = [f for f in schema.features if f.kind == "categorical" and f.categories is None]
    cardinalities = {}
    if coded:
        top = data.agg(*[F.max(_col(f.name)).alias(f"m{i}") for i, f in enumerate(coded)]).first()
        for i, f in enumerate(coded):
            if top[f"m{i}"] is not None:
                cardinalities[f.name] = max(int(top[f"m{i}"]) + 1, f.cardinality)

    eval_set = None
    if eval_df is not None:
        ev_cols, ev_names, _ = _feature_columns(eval_df, names_of(features_col, names), skip)
        if ev_names != names:
            raise ValueError(f"eval_df features {ev_names} differ from the training features")
        ev_extra = [_col(label_col)]
        if weight_col is not None:
            ev_extra.append(_col(weight_col).cast("double").alias(weight_col))
        if group_col is not None:
            ev_extra.append(_col(group_col))
        ev = eval_df.select(*ev_cols, *ev_extra).toPandas()
        ev_w = None if weight_col is None else ev[weight_col].to_numpy()
        eval_set = (ev[names], ev[label_col].to_numpy(), ev_w)
        if group_col is not None:
            eval_set = (ev[names], ev[label_col].to_numpy(), ev[group_col].to_numpy(), ev_w)

    job = prepare(
        est,
        sample_X,
        sample_y,
        n_rows=n_rows,
        total_weight=total_weight,
        classes=classes,
        cardinalities=cardinalities,
        eval_set=eval_set,
        memory_limit=memory_limit,
        timeout=timeout,
    )
    workers = int(num_workers or spark.sparkContext.defaultParallelism)
    if workers < 1:
        raise ValueError(f"num_workers must be at least 1, got {workers}")
    # Rows are numbered from the input's layout before any shuffle, and row
    # sampling keys on these numbers: the model does not depend on which task
    # gets which rows. Range partitioning keeps the numbers of a task in runs.
    # mapInArrow cannot read columns whose names hold dots: plain names inside.
    safe = [f"_bf_x{i}" for i in range(len(names))] + ["_bf_y"]
    safe += ["_bf_w"] if weight_col is not None else []
    safe += ["_bf_g"] if group_col is not None else []
    data = data.toDF(*safe).withColumn(_ROW, F.monotonically_increasing_id())
    if group_col is not None:
        # Every row of a query group on one task (rankers need whole groups).
        data = data.repartition(workers, "_bf_g").sortWithinPartitions(_ROW)
    elif data.rdd.getNumPartitions() != workers:
        data = data.repartitionByRange(workers, _ROW).sortWithinPartitions(_ROW)
    out_schema = "model binary, error string, kind string"
    task = _fit_task(job, names, weight_col is not None, group_col is not None)
    rows = data.mapInArrow(task, out_schema, barrier=True).collect()
    for r in rows:
        if r["error"] is not None:
            raise worker_error(r["kind"], r["error"])
    models = [r["model"] for r in rows if r["model"] is not None]
    if len(models) != 1:
        raise RuntimeError(f"internal error: {len(models)} models returned")
    model = BambooForestEstimator.from_bytes(bytes(models[0]))
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=user_jobs)
    if getattr(estimator, "early_stopping", None) is not None:
        model.set_params(early_stopping=estimator.get_params()["early_stopping"])
    return model


def names_of(features_col: str | Sequence[str] | None, expanded: list[str]) -> Any:
    """Source columns behind expanded feature names (for the eval DataFrame)."""
    if features_col is not None:
        return features_col
    out: list[str] = []
    for n in expanded:
        m = re.fullmatch(r"(.*)\[\d+\]", n)
        src = m.group(1) if m else n
        if src not in out:
            out.append(src)
    return out


def _group_key(column: Any, dtype: Any) -> Any:
    """Query group keys: integer ids as they are, other ids hashed.

    Missing ids (null, NaN) stay null, and the tasks reject them: hashing would
    turn them into one made-up group.
    """
    from pyspark.sql import functions as F  # noqa: N812
    from pyspark.sql.types import ByteType, DoubleType, FloatType, IntegerType, LongType, ShortType

    if isinstance(dtype, (ByteType, ShortType, IntegerType, LongType)):
        return column.cast("long")
    missing = column.isNull()
    if isinstance(dtype, (FloatType, DoubleType)):
        missing = missing | F.isnan(column)
    return F.when(missing, F.lit(None).cast("long")).otherwise(F.xxhash64(column))


def _fit_task(job: Job, names: list[str], weighted: bool, grouped: bool = False) -> Any:
    """Build the function every barrier task runs on its Arrow batches.

    A batch holds the features (``names``, in order), the label, the weight
    when ``weighted``, the query group when ``grouped``, then the row numbers.
    """
    k = len(names)

    def task(batches: Iterator[Any]) -> Iterator[Any]:
        import pyarrow as pa
        from pyspark import BarrierTaskContext

        ctx = BarrierTaskContext.get()
        rank = ctx.partitionId()
        host = ctx.getTaskInfos()[rank].address.rsplit(":", 1)[0].strip("[]")

        def column(batch: Any, i: int) -> np.ndarray:
            return np.asarray(batch.column(i).to_numpy(zero_copy_only=False))

        def chunks() -> Iterator[tuple[Any, ...]]:
            for batch in batches:
                # The features under their names, without copying.
                X = pa.RecordBatch.from_arrays(batch.columns[:k], names=names)
                w = column(batch, k + 1) if weighted else None
                rows = column(batch, batch.num_columns - 1).astype(np.uint64)
                if grouped:
                    yield X, column(batch, k), w, rows, column(batch, batch.num_columns - 2)
                else:
                    yield X, column(batch, k), w, rows

        model, error, kind = None, None, None
        try:
            model = fit_worker(job, chunks(), rank=rank, exchange=ctx.allGather, host=host)
        except Exception as e:  # sent to the driver: a retried stage would fail alike
            error, kind = str(e), type(e).__name__
            if isinstance(e, ConnectionError):
                kind = "ConnectionError"
        if rank == 0 or error is not None:
            yield pa.RecordBatch.from_arrays(
                [
                    pa.array([model if rank == 0 else None], pa.binary()),
                    pa.array([error], pa.string()),
                    pa.array([kind], pa.string()),
                ],
                names=["model", "error", "kind"],
            )

    return task


#: The model a Python worker process last loaded, by fit token.
_LOADED: dict[str, BambooForestEstimator] = {}


def transform(
    estimator: BambooForestEstimator,
    df: Any,
    *,
    output_col: str = "prediction",
    method: str = "predict",
) -> Any:
    """Add the predictions of a fitted estimator as a column of ``df``.

    Parameters
    ----------
    estimator : estimator
        A fitted estimator (from :func:`fit`, or fitted locally on columns of
        the same names).
    df : pyspark.sql.DataFrame
        Rows to predict; holds the estimator's feature columns (array and vector
        columns are expanded as :func:`fit` expands them).
    output_col : str
        Name of the new column.
    method : str
        Estimator method: ``"predict"``, ``"predict_proba"``, ... Two-dimensional
        results become arrays of doubles.

    Returns
    -------
    pyspark.sql.DataFrame
        ``df`` with ``output_col`` appended.
    """
    _spark()
    from pyspark.sql import types as T  # noqa: N812

    estimator._check_fitted()
    if not callable(getattr(estimator, method, None)) or method.startswith("_"):
        raise ValueError(f"{type(estimator).__name__} has no method {method!r}")
    if output_col in df.columns:
        raise ValueError(f"column {output_col!r} already exists")
    feature_names = list(estimator._schema.sources)
    columns, names, plain = _feature_columns(df, names_of(None, feature_names), set())
    if names != feature_names:
        raise ValueError(f"the DataFrame gives the features {names}, the model {feature_names}")
    # The result type, from one prediction on a row of zeros.
    probe = np.asarray(getattr(estimator, method)({n: np.zeros(1) for n in feature_names}))
    if probe.ndim == 2:
        out_type: Any = T.ArrayType(T.DoubleType())
    elif probe.dtype.kind in "iu":
        out_type = T.LongType()
    elif probe.dtype.kind == "b":
        out_type = T.BooleanType()
    elif probe.dtype.kind == "f":
        out_type = T.DoubleType()
    else:
        out_type = T.StringType()
    spark = df.sparkSession
    jobs = _task_cpus(spark)
    shipped = spark.sparkContext.broadcast(estimator.to_bytes())
    token = secrets.token_hex(16)
    # Arrow batch positions of the features: columns of ``df`` used as they are,
    # then hidden columns for expanded or cast ones.
    n_orig = len(df.columns)
    hidden = [
        c.alias(f"__bamboo_forest_{i}")
        for i, (c, n) in enumerate(zip(columns, names, strict=True))
        if n not in plain
    ]
    positions, extra = [], 0
    for n in names:
        if n in plain:
            positions.append(df.columns.index(n))
        else:
            positions.append(n_orig + extra)
            extra += 1
    data = df.select("*", *hidden) if hidden else df
    # mapInArrow cannot read columns whose names hold dots: plain names inside,
    # the original ones restored after.
    data = data.toDF(*[f"_bf_c{i}" for i in range(len(data.columns))])
    out_schema = T.StructType(
        [
            *(T.StructField(f"_bf_c{i}", f.dataType, f.nullable) for i, f in enumerate(df.schema)),
            T.StructField(output_col, out_type),
        ]
    )

    def task(batches: Iterator[Any]) -> Iterator[Any]:
        import pyarrow as pa

        model = _LOADED.get(token)
        if model is None:
            model = BambooForestEstimator.from_bytes(shipped.value)
            if hasattr(model, "n_jobs"):
                model.set_params(n_jobs=jobs)
            _LOADED.clear()
            _LOADED[token] = model
        predict = getattr(model, method)
        for batch in batches:
            X = pa.RecordBatch.from_arrays(
                [batch.column(i) for i in positions], names=feature_names
            )
            pred = np.asarray(predict(X))
            if pred.ndim == 2:
                k = pred.shape[1]
                offsets = pa.array(np.arange(0, len(pred) * k + 1, k, dtype=np.int32))
                col = pa.ListArray.from_arrays(offsets, pa.array(pred.ravel(), pa.float64()))
            elif out_type == T.StringType():
                col = pa.array([str(v) for v in pred.tolist()], pa.string())
            else:
                col = pa.array(pred)
            yield pa.RecordBatch.from_arrays(
                [*batch.columns[:n_orig], col], names=[*batch.schema.names[:n_orig], output_col]
            )

    return data.mapInArrow(task, out_schema).toDF(*df.columns, output_col)
